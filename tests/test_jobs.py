"""Tests for the background job registry. Stdlib only, no Solibri needed:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import threading
import time
import unittest

from solibri_loop.jobs import DONE, FAILED, RUNNING, JobBusy, JobRunner


def _slow(seconds: float, value=None):
    time.sleep(seconds)
    return {"value": value}


class JobRunnerTest(unittest.TestCase):
    def setUp(self):
        self.runner = JobRunner()

    def test_start_returns_immediately_and_finishes(self):
        t0 = time.monotonic()
        job = self.runner.start("check", _slow, args={"seconds": 0.3, "value": 1})
        self.assertLess(time.monotonic() - t0, 0.25, "start() must not block")
        self.assertEqual(job.state, RUNNING)

        self.assertTrue(job.wait(5))
        self.assertEqual(job.state, DONE)
        self.assertEqual(job.result, {"value": 1})
        self.assertIsNotNone(job.finished)

    def test_failure_is_captured_not_raised(self):
        def boom(**kwargs):
            raise RuntimeError("Solibri is busy")

        job = self.runner.start("check", boom)
        self.assertTrue(job.wait(5))
        self.assertEqual(job.state, FAILED)
        self.assertEqual(job.error, "Solibri is busy")
        self.assertEqual(job.error_type, "RuntimeError")
        self.assertIn("error", job.summary())

    def test_args_are_passed_through(self):
        job = self.runner.start("ito_calculate", _slow,
                                args={"seconds": 0.05, "value": "uuid-123"})
        job.wait(5)
        self.assertEqual(job.result["value"], "uuid-123")
        self.assertEqual(job.summary()["args"], {"seconds": 0.05, "value": "uuid-123"})

    def test_exclusive_group_refuses_second_job_and_names_the_occupant(self):
        first = self.runner.start("check", _slow, args={"seconds": 0.5}, group="solibri")
        with self.assertRaises(JobBusy) as ctx:
            self.runner.start("ito_calculate", _slow, args={"seconds": 0.1},
                              group="solibri")
        self.assertEqual(ctx.exception.job_id, first.id)
        self.assertIn(first.id, str(ctx.exception))

        first.wait(5)
        # once it is done the slot frees up again
        second = self.runner.start("ito_calculate", _slow, args={"seconds": 0.05},
                                   group="solibri")
        self.assertTrue(second.wait(5))

    def test_different_groups_do_not_collide(self):
        a = self.runner.start("a", _slow, args={"seconds": 0.2}, group="one")
        b = self.runner.start("b", _slow, args={"seconds": 0.2}, group="two")
        self.assertTrue(a.wait(5) and b.wait(5))

    def test_max_concurrent_is_enforced(self):
        runner = JobRunner(max_concurrent=2)
        jobs = [runner.start("j", _slow, args={"seconds": 0.4}) for _ in range(2)]
        with self.assertRaises(JobBusy):
            runner.start("j", _slow, args={"seconds": 0.1})
        for job in jobs:
            job.wait(5)

    def test_retention_prunes_oldest_finished_but_keeps_running(self):
        runner = JobRunner(keep=2)
        for _ in range(5):
            runner.start("j", _slow, args={"seconds": 0.0}).wait(5)
        self.assertEqual(len(runner.list()), 2)

        running = runner.start("long", _slow, args={"seconds": 0.4})
        for _ in range(5):
            runner.start("j", _slow, args={"seconds": 0.0}).wait(5)
        self.assertIsNotNone(runner.find(running.id), "a running job must never be pruned")
        running.wait(5)

    def test_running_list_filters_by_group(self):
        job = self.runner.start("check", _slow, args={"seconds": 0.3}, group="solibri")
        self.assertEqual([j.id for j in self.runner.running("solibri")], [job.id])
        self.assertEqual(self.runner.running("other"), [])
        job.wait(5)

    def test_elapsed_grows_then_freezes(self):
        job = self.runner.start("j", _slow, args={"seconds": 0.2})
        time.sleep(0.05)
        self.assertGreater(job.elapsed, 0.0)
        job.wait(5)
        frozen = job.elapsed
        time.sleep(0.05)
        self.assertEqual(job.elapsed, frozen)

    def test_wait_timeout_returns_false_and_job_keeps_running(self):
        job = self.runner.start("check", _slow, args={"seconds": 0.4})
        self.assertFalse(job.wait(0.05))
        self.assertEqual(job.state, RUNNING)
        self.assertTrue(job.wait(5), "the job must still finish on its own")
        self.assertEqual(job.state, DONE)

    def test_forget_refuses_running_and_drops_finished(self):
        job = self.runner.start("j", _slow, args={"seconds": 0.3})
        with self.assertRaises(JobBusy):
            self.runner.forget(job.id)
        job.wait(5)
        self.assertTrue(self.runner.forget(job.id))
        self.assertIsNone(self.runner.find(job.id))
        self.assertFalse(self.runner.forget(job.id))

    def test_concurrent_starts_do_not_break_exclusivity(self):
        """Two threads racing to start in the same group: exactly one wins."""
        results, errors = [], []
        barrier = threading.Barrier(2)

        def attempt():
            barrier.wait()
            try:
                results.append(self.runner.start("check", _slow, args={"seconds": 0.3},
                                                group="solibri"))
            except JobBusy as e:
                errors.append(e)

        threads = [threading.Thread(target=attempt) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].job_id, results[0].id)
        results[0].wait(5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
