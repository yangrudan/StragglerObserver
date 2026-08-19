import unittest

from megatron_straggler_patch.execution import current_execution, execution_scope


class TestExecutionContext(unittest.TestCase):
    def test_scope_propagates_and_resets_metadata(self):
        self.assertIsNone(current_execution())
        with execution_scope(7, 2, 8, 1) as execution:
            self.assertIs(current_execution(), execution)
            self.assertEqual(execution.iteration_id, 7)
            self.assertEqual(execution.microbatch_id, 2)
            self.assertEqual(execution.num_microbatches, 8)
            self.assertEqual(execution.vp_stage, 1)
            self.assertEqual(execution.next_call("mlp"), 0)
            self.assertEqual(execution.next_call("mlp"), 1)
        self.assertIsNone(current_execution())


if __name__ == "__main__":
    unittest.main()
