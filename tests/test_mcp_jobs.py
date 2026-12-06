"""End-to-end tests of the background-job tool contract, against a FAKE plugin.

No Solibri, no HTTP: the shared SuperuserClient's methods are swapped for ones we can hold
open with an Event, which is exactly the situation that used to lose results - a check that
outlives the tool call.

    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import asyncio
import threading
import unittest

from solibri_loop import mcp_server as m


class FakePlugin:
    """Stands in for SuperuserClient. `release` decides when the heavy call returns."""

    def __init__(self):
        self.release = threading.Event()
        self.check_calls = 0
        self.ito_calls = 0
        self.reachable = True

    def ping(self) -> bool:
        return self.reachable

    def check(self, timeout=None):
        self.check_calls += 1
        self.release.wait(5)
        return {"count": 1, "results": [{"name": "Clash", "severity": "CRITICAL"}]}

    def ito_calculate(self, ito_id=None, timeout=None):
        self.ito_calls += 1
        self.release.wait(5)
        return {"calculated": "all", "definitions": 2}


class JobToolsTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakePlugin()
        self._saved = (m._client.ping, m._client.check, m._client.ito_calculate)
        m._client.ping = self.fake.ping
        m._client.check = self.fake.check
        m._client.ito_calculate = self.fake.ito_calculate
        m._jobs._jobs.clear()

    def tearDown(self):
        m._client.ping, m._client.check, m._client.ito_calculate = self._saved
        self.fake.release.set()
        m._jobs._jobs.clear()

    def run_await(self, coro_factory, timeout=10):
        """Run one tool coroutine and enforce a deadline (a hang must fail, not stall CI)."""
        async def go():
            return await asyncio.wait_for(coro_factory(), timeout)
        return asyncio.run(go())

    # -- the core promise: a result longer than the tool call is not lost ----
    def test_check_returns_early_then_result_is_retrievable(self):
        started = self.run_await(lambda: m.solibri_check(confirm=True, wait_seconds=0.1))
        self.assertEqual(started["state"], "running")
        job_id = started["jobId"]
        self.assertIn("hint", started)
        self.assertNotIn("result", started, "no payload before the job is done")

        # polling mid-run is a pure read and must not touch the plugin
        polled = self.run_await(lambda: m.solibri_job_status(job_id))
        self.assertEqual(polled["state"], "running")
        self.assertEqual(self.fake.check_calls, 1)

        self.fake.release.set()
        done = self.run_await(lambda: m.solibri_job_result(job_id))
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["result"]["count"], 1)

    def test_check_start_does_not_wait_then_completes(self):
        started = self.run_await(lambda: m.solibri_check_start(confirm=True))
        self.assertEqual(started["state"], "running")
        self.fake.release.set()
        result = self.run_await(lambda: m.solibri_job_result(started["jobId"]))
        self.assertEqual(result["result"]["results"][0]["severity"], "CRITICAL")

    def test_ito_calculate_has_the_same_contract(self):
        started = self.run_await(lambda: m.solibri_ito_calculate_start(confirm=True))
        listed = self.run_await(m.solibri_jobs)
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["running"], 1)
        self.assertEqual(listed["jobs"][0]["jobId"], started["jobId"])
        self.assertEqual(listed["jobs"][0]["kind"], "ito_calculate")
        self.fake.release.set()
        result = self.run_await(lambda: m.solibri_job_result(started["jobId"]))
        self.assertEqual(result["result"]["calculated"], "all")

    def test_short_job_returns_result_inline(self):
        self.fake.release.set()  # finishes immediately
        out = self.run_await(lambda: m.solibri_check(confirm=True, wait_seconds=5))
        self.assertEqual(out["state"], "done")
        self.assertEqual(out["result"]["count"], 1)

    # -- the safety properties --------------------------------------------
    def test_second_check_attaches_instead_of_starting_a_second_run(self):
        first = self.run_await(lambda: m.solibri_check(confirm=True, wait_seconds=0.05))
        second = self.run_await(lambda: m.solibri_check(confirm=True, wait_seconds=0.05))
        self.assertEqual(first["jobId"], second["jobId"])
        self.assertTrue(second.get("attachedToRunningJob"))
        self.assertEqual(self.fake.check_calls, 1, "must not run checking twice")

    def test_ito_is_refused_while_a_check_runs(self):
        self.run_await(lambda: m.solibri_check_start(confirm=True))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_await(lambda: m.solibri_ito_calculate_start(confirm=True))
        self.assertIn("already running", str(ctx.exception))
        self.assertEqual(self.fake.ito_calls, 0)

    def test_confirm_gate_still_applies_to_the_async_paths(self):
        for factory in (lambda: m.solibri_check(confirm=False),
                        lambda: m.solibri_check_start(confirm=False),
                        lambda: m.solibri_ito_calculate_start(confirm=False)):
            with self.assertRaises(ValueError):
                self.run_await(factory)
        self.assertEqual(self.fake.check_calls, 0)

    def test_unreachable_plugin_fails_fast_instead_of_queueing_a_doomed_job(self):
        self.fake.reachable = False
        with self.assertRaises(RuntimeError) as ctx:
            self.run_await(lambda: m.solibri_check_start(confirm=True))
        self.assertIn("not answering", str(ctx.exception))
        self.assertEqual(self.fake.check_calls, 0)
        self.assertEqual(self.run_await(m.solibri_jobs)["count"], 0)

    def test_unknown_job_id_is_reported_with_the_known_ones(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_await(lambda: m.solibri_job_status("nope"))
        self.assertIn("unknown job", str(ctx.exception))

    def test_forget_refuses_running_job_and_frees_finished_one(self):
        started = self.run_await(lambda: m.solibri_check_start(confirm=True))
        with self.assertRaises(RuntimeError):
            self.run_await(lambda: m.solibri_job_forget(started["jobId"]))
        self.fake.release.set()
        self.run_await(lambda: m.solibri_job_result(started["jobId"]))
        forgotten = self.run_await(lambda: m.solibri_job_forget(started["jobId"]))
        self.assertTrue(forgotten["forgotten"])
        self.assertEqual(self.run_await(m.solibri_jobs)["count"], 0)

    def test_failed_job_surfaces_the_error_not_an_exception(self):
        def boom(timeout=None):
            raise RuntimeError("Solibri is busy")
        m._client.check = boom
        out = self.run_await(lambda: m.solibri_check(confirm=True, wait_seconds=5))
        self.assertEqual(out["state"], "failed")
        self.assertEqual(out["error"], "Solibri is busy")
        self.assertEqual(out["errorType"], "RuntimeError")

    # -- registration sanity ----------------------------------------------
    def test_new_tools_are_registered_and_non_blocking(self):
        import inspect
        tools = asyncio.run(m.mcp.list_tools())
        names = {t.name for t in tools}
        for name in ("solibri_check_start", "solibri_ito_calculate_start",
                     "solibri_job_status", "solibri_job_result", "solibri_jobs",
                     "solibri_job_forget"):
            self.assertIn(name, names)
            self.assertTrue(inspect.iscoroutinefunction(getattr(m, name)),
                            f"{name} must run off the event loop")


if __name__ == "__main__":
    unittest.main(verbosity=2)
