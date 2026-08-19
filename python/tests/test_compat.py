import unittest

from megatron_straggler_patch.compat import StragglerDetector


class StragglerDetectorCompatibilityTest(unittest.TestCase):
    def setUp(self):
        StragglerDetector._instance = None

    def tearDown(self):
        detector = StragglerDetector()
        detector.close()
        StragglerDetector._instance = None

    def test_singleton_and_context_shape(self):
        first = StragglerDetector()
        second = StragglerDetector()

        self.assertIs(first, second)
        self.assertIs(first(bdata=True), first)
        self.assertTrue(first.bdata)
        with first as entered:
            self.assertIs(entered, first)

    def test_report_never_requests_collective_exit(self):
        detector = StragglerDetector()
        self.assertFalse(detector.report(123.0, 10))
        self.assertEqual(detector.elapsed(), (0.0, 0.0, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
