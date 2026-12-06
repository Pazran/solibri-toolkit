"""Background job registry for the long-running Solibri operations.

Why this exists
---------------
`POST check` and `POST ito/calculate` block until Solibri has finished - minutes on a real
federated model, and up to half an hour on a big one. The plugin runs them on an HTTP
handler thread (not the EDT) and answers 409 while `SMC.isBusy()`, so the server side is
synchronous by construction and there is no job id to poll.

Blocking an MCP tool for that long is lossy: if the client's tool timeout is shorter than
the run, the result is thrown away while Solibri keeps working - the outcome becomes
unobservable and un-repeatable without re-running the whole check. So the *client* keeps
the job: the blocking call moves to a background thread, `start()` returns a job id
immediately, and status/result are pure-Python reads that never touch Solibri (safe to
poll while the heavy call occupies the plugin).

This module is deliberately MCP-agnostic and stdlib-only so `cli.py` can use it too.

Guarantees
----------
- One heavy job at a time per exclusive group. `check` and `ito` share the "solibri"
  group, because both occupy the whole application: overlapping them would just earn a
  409 from the plugin and a confusing failure.
- A starting job is rejected with `JobBusy` carrying the id of the job already running,
  so the caller can poll that one instead of retrying blindly.
- State is thread-safe; results are never partially visible (`running -> done|failed`).
- No cancellation: a blocking SDK call cannot be interrupted honestly, so the API does
  not pretend to offer it. `abandon()` exists only to drop our reference to the payload.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Job", "JobBusy", "JobNotFound", "JobRunner"]

RUNNING = "running"
DONE = "done"
FAILED = "failed"

# Terminal states, kept ordered for pruning.
_TERMINAL = (DONE, FAILED)


class JobBusy(RuntimeError):
    """An exclusive slot is already occupied. `job_id` names the occupant."""

    def __init__(self, message: str, job_id: str):
        super().__init__(message)
        self.job_id = job_id


class JobNotFound(KeyError):
    def __init__(self, job_id: str):
        super().__init__(job_id)
        self.job_id = job_id


@dataclass
class Job:
    """One background operation. Treat fields as read-only from outside the runner."""

    id: str
    kind: str
    args: dict = field(default_factory=dict)
    group: Optional[str] = None
    state: str = RUNNING
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    result: Any = None
    error: Optional[str] = None
    error_type: Optional[str] = None

    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.started

    @property
    def terminal(self) -> bool:
        return self.state in _TERMINAL

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until terminal or `timeout`. True when terminal (done OR failed)."""
        return self._done.wait(timeout)

    def summary(self) -> dict:
        """Cheap, payload-free view - what a status poll should return."""
        out: dict = {
            "jobId": self.id,
            "kind": self.kind,
            "state": self.state,
            "args": self.args,
            "elapsedSeconds": round(self.elapsed, 2),
        }
        if self.state == RUNNING:
            out["hint"] = ("still running in Solibri; poll solibri_job_status. Safe to "
                           "poll - it does not touch Solibri.")
        elif self.state == FAILED:
            out["error"] = self.error
            out["errorType"] = self.error_type
        else:
            out["finishedAt"] = round(self.finished or 0.0, 3)
        return out


class JobRunner:
    """Thread-backed job registry with an exclusive slot per group.

    max_concurrent caps total live jobs (a safety net; the real limit is exclusivity).
    keep bounds how many FINISHED jobs are retained for later inspection - pruned both when
    a job starts and when one finishes, so the bound holds exactly (a running job is never
    pruned).
    """

    def __init__(self, max_concurrent: int = 4, keep: int = 20):
        self.max_concurrent = max_concurrent
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # ---- introspection ---------------------------------------------------
    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def find(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda j: j.started, reverse=True)

    def running(self, group: Optional[str] = None) -> list[Job]:
        return [j for j in self.list() if j.state == RUNNING
                and (group is None or j.group == group)]

    # ---- execution -------------------------------------------------------
    def start(self, kind: str, fn: Callable[..., Any], *, args: Optional[dict] = None,
              group: Optional[str] = None, timeout: Optional[float] = None) -> Job:
        """Run `fn(**args)` on a daemon thread and return the job immediately.

        fn is called with the given kwargs. A blocking operation must be given a generous
        `timeout` for its own socket level, since nothing here will interrupt it.

        Raises JobBusy when `group` already has a running job, or when max_concurrent
        live jobs are in flight.
        """
        kwargs = dict(args or {})
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, args=kwargs, group=group)

        with self._lock:
            if group is not None:
                for other in self._jobs.values():
                    if other.group == group and other.state == RUNNING:
                        raise JobBusy(
                            f"{kind} not started: another Solibri job is already running "
                            f"({other.kind} {other.id}, {other.elapsed:.0f}s). Poll it with "
                            f"solibri_job_status(job_id={other.id!r}) instead of starting a "
                            f"second one - Solibri would answer 409 anyway.",
                            other.id,
                        )
            live = sum(1 for j in self._jobs.values() if j.state == RUNNING)
            if live >= self.max_concurrent:
                raise JobBusy(
                    f"{kind} not started: {live} jobs already in flight "
                    f"(max_concurrent={self.max_concurrent}).", "")
            self._jobs[job.id] = job
            self._prune_locked()

        def run() -> None:
            try:
                result = fn(**kwargs)
            except BaseException as e:  # noqa: BLE001 - job must always reach a terminal state
                job.error = str(e) or repr(e)
                job.error_type = type(e).__name__
                job.state = FAILED
            else:
                job.result = result
                job.state = DONE
            finally:
                job.finished = time.time()
                job._done.set()
                with self._lock:
                    # Prune here as well as on start: otherwise the job that finished last
                    # would sit one above `keep` until the next start().
                    self._prune_locked()

        thread = threading.Thread(target=run, name=f"solibri-job-{kind}-{job.id}",
                                  daemon=True)
        thread.start()
        if timeout is not None:
            job.wait(timeout)  # convenience handle for callers that want start-and-wait
        return job

    # ---- retention -------------------------------------------------------
    def _prune_locked(self) -> None:
        finished = [j for j in self._jobs.values() if j.terminal]
        if len(finished) <= self.keep:
            return
        finished.sort(key=lambda j: j.finished or j.started)
        for job in finished[:len(finished) - self.keep]:
            self._jobs.pop(job.id, None)

    def forget(self, job_id: str) -> bool:
        """Drop a FINISHED job (and its payload) from the registry. Refuses if running."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if not job.terminal:
                raise JobBusy(f"job {job_id} is still running; cannot forget it", job_id)
            del self._jobs[job_id]
            return True
