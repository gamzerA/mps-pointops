import unittest

from check_release_runs import WORKFLOWS, check


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.sha = "a" * 40
        self.run = dict(id=123, run_number=1, run_attempt=1, event="push",
                        head_branch="main", head_sha=self.sha, status="completed", conclusion="success")
        self.jobs = [dict(name=n, head_sha=self.sha, conclusion="success")
                     for names in WORKFLOWS.values() for n in names]

    def fetch(self, path):
        if path.startswith("workflows/"):
            return {"workflow_runs": [self.run]}
        return {"jobs": self.jobs}

    def test_success(self):
        evidence = check(self.sha, self.fetch)
        self.assertEqual(len(evidence["workflows"]), 2)
        self.assertEqual(sum(len(w["jobs"]) for w in evidence["workflows"].values()), 7)

    def test_reject_unrelated_or_pending_run(self):
        for field, value in [("head_branch", "other"), ("head_sha", "b" * 40),
                             ("event", "pull_request"), ("conclusion", "failure"),
                             ("status", "in_progress")]:
            with self.subTest(field=field):
                old = self.run[field]
                self.run[field] = value
                with self.assertRaises(ValueError):
                    check(self.sha, self.fetch)
                self.run[field] = old

    def test_reject_skips_and_wrong_sha(self):
        for field, value in [("conclusion", "skipped"), ("head_sha", "b"*40)]:
            job = self.jobs[-1]
            old = job[field]
            job[field] = value
            with self.assertRaisesRegex(ValueError, "Chamfer"):
                check(self.sha, self.fetch)
            job[field] = old

    def test_latest_failure_blocks_older_success(self):
        def fetch(path):
            return {"workflow_runs": [self.run, dict(self.run, run_number=2, conclusion="failure")]}
        with self.assertRaises(ValueError):
            check(self.sha, fetch)


if __name__ == "__main__":
    unittest.main()
