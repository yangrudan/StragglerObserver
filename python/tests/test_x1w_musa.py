import unittest

from megatron_straggler_patch.platforms.x1w_musa import _checkpoint_bytes, _wrap_checkpoint_preload


class FakeTensor:
    def __init__(self, elements, element_size):
        self.elements = elements
        self.bytes_per_element = element_size

    def numel(self):
        return self.elements

    def element_size(self):
        return self.bytes_per_element


class TestX1WMusaAdapter(unittest.TestCase):
    def test_checkpoint_bytes_ignores_malformed_entries(self):
        buckets = [
            ("file", "key", ([], [(None, FakeTensor(8, 4)), (None, FakeTensor(3, 2))])),
            ("malformed",),
        ]
        self.assertEqual(_checkpoint_bytes(buckets), 38)

    def test_checkpoint_wrapper_preserves_staticmethod(self):
        class Writer:
            @staticmethod
            def preload_tensors(write_buckets, non_blocking=True):
                return write_buckets, non_blocking

        self.assertTrue(_wrap_checkpoint_preload(Writer))
        self.assertIsInstance(vars(Writer)["preload_tensors"], staticmethod)
        buckets = [("file", "key", ([], []))]
        self.assertEqual(Writer.preload_tensors(buckets, False), (buckets, False))
        self.assertFalse(_wrap_checkpoint_preload(Writer))


if __name__ == "__main__":
    unittest.main()
