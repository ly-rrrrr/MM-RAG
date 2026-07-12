import unittest


class IncrementalIndexingPlanTest(unittest.TestCase):
    def test_parent_hash_diff_keeps_removes_and_adds_with_duplicate_hashes(self):
        from app.services.incremental_index import plan_parent_hash_diff

        plan = plan_parent_hash_diff(
            old_hashes=["same", "same", "removed"],
            new_hashes=["same", "added"],
        )

        self.assertEqual(plan.reused_hashes, ["same"])
        self.assertCountEqual(plan.removed_hashes, ["same", "removed"])
        self.assertCountEqual(plan.added_hashes, ["added"])

    def test_parent_hash_diff_reports_no_work_when_hashes_match(self):
        from app.services.incremental_index import plan_parent_hash_diff

        plan = plan_parent_hash_diff(
            old_hashes=["a", "b"],
            new_hashes=["b", "a"],
        )

        self.assertEqual(plan.reused_hashes, ["a", "b"])
        self.assertEqual(plan.removed_hashes, [])
        self.assertEqual(plan.added_hashes, [])
        self.assertFalse(plan.has_changes)


if __name__ == "__main__":
    unittest.main()
