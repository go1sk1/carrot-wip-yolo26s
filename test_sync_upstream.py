import contextlib
import io
import unittest
from sync_upstream import sync, UPSTREAM, TARGET

class FakeApi:
    def __init__(self, source, dest, status="ahead", current=None):
        self.source, self.dest, self.status, self.current = source, dest, status, current
        self.writes = []
    def branches(self, repo):
        return self.source if repo == UPSTREAM else self.dest
    def request(self, method, path, payload=None):
        if "/compare/" in path:
            return {"status": self.status}
        if method == "GET":
            return {"object": {"sha": self.current or "old"}}
        self.writes.append((method, path, payload))
        return {}

class SyncTests(unittest.TestCase):
    def run_sync(self, api, apply=True):
        with contextlib.redirect_stdout(io.StringIO()):
            return sync(api, apply)

    def test_create_and_fast_forward(self):
        api = FakeApi({"carrot": "new", "carrot-wip": "new"}, {"carrot-wip": "old"})
        self.assertEqual(self.run_sync(api), 0)
        self.assertEqual([w[0] for w in api.writes], ["POST", "PATCH"])
        self.assertIs(api.writes[1][2]["force"], False)

    def test_owned_branches_and_removed_upstream_are_preserved(self):
        api = FakeApi({"sidevision-review": "new", "baseline-test": "new",
                       "sync-maintenance": "new", "carrot": "same"},
                      {"sidevision-review": "private", "removed-upstream": "keep", "carrot": "same"})
        self.assertEqual(self.run_sync(api), 0)
        self.assertEqual(api.writes, [])

    def test_divergence_and_rewind_are_blocked(self):
        for status in ("diverged", "behind"):
            with self.subTest(status=status):
                api = FakeApi({"carrot": "new"}, {"carrot": "old"}, status)
                self.assertEqual(self.run_sync(api), 1)
                self.assertEqual(api.writes, [])

    def test_concurrent_change_is_preserved(self):
        api = FakeApi({"carrot": "new"}, {"carrot": "old"}, current="someone-else")
        self.assertEqual(self.run_sync(api), 1)
        self.assertEqual(api.writes, [])

    def test_namespaced_branch_is_not_synced(self):
        api = FakeApi({"user/carrot-wip": "new"}, {"user/carrot-wip": "old"})
        self.assertEqual(self.run_sync(api), 0)
        self.assertEqual(api.writes, [])

    def test_only_exact_two_branch_names_are_written(self):
        source = {name: "new" for name in (
            "carrot", "carrot-wip", "carrot-experiment", "carrot-wip-test",
            "apilot-c2", "c3-wip", "someone/carrot", "sidevision-review")}
        api = FakeApi(source, {})
        self.assertEqual(self.run_sync(api), 0)
        self.assertEqual([w[2]["ref"] for w in api.writes],
                         ["refs/heads/carrot", "refs/heads/carrot-wip"])

    def test_dry_run_does_not_write(self):
        api = FakeApi({"carrot": "new"}, {})
        self.assertEqual(self.run_sync(api, False), 0)
        self.assertEqual(api.writes, [])

if __name__ == "__main__":
    unittest.main()
