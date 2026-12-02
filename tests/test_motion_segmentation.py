import unittest

import numpy as np

from data_processing.motion_segmentation import MotionSegmentation


class MotionSegmentationBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.segmentation = MotionSegmentation.__new__(MotionSegmentation)

    def test_local_minima_search_clamps_detection_to_signal_bounds(self):
        signal = np.array([0.0, 1.0, 2.0])

        for backward in (True, False):
            with self.subTest(backward=backward):
                result = self.segmentation._find_local_minima(
                    signal, detection=len(signal), window=30, backward=backward
                )
                self.assertGreaterEqual(result, 0)
                self.assertLess(result, len(signal))

    def test_local_minima_search_handles_empty_window_at_signal_edge(self):
        signal = np.array([1.0, 2.0, 3.0])

        self.assertEqual(self.segmentation._find_local_minima(signal, 0, backward=True), 0)
        self.assertEqual(self.segmentation._find_local_minima(signal, 2, backward=False), 2)

    def test_local_minima_search_rejects_empty_signal(self):
        with self.assertRaisesRegex(ValueError, "empty signal"):
            self.segmentation._find_local_minima(np.array([]), 0)

    def test_motion_offset_detection_at_last_sample_stays_in_bounds(self):
        self.segmentation.wrist_velocity = np.array([0.0, 0.0, 0.0, 1.0])

        onset, offset = self.segmentation.get_onset_offset()

        self.assertGreaterEqual(onset, 0)
        self.assertGreaterEqual(offset, 0)
        self.assertLess(offset, len(self.segmentation.wrist_velocity))

    def test_transport_event_handles_empty_intervals_and_end_at_signal_size(self):
        self.segmentation.wrist_marker = np.zeros((3, 8))
        self.segmentation.cup_centers = [np.zeros(3), np.ones(3)]
        self.segmentation.onset_idx = 3
        self.segmentation.drinking_start_idx = 3
        self.segmentation.drinking_end_idx = 5
        self.segmentation.offset_idx = 8

        start, end = self.segmentation.get_transporting_event()

        self.assertEqual(start, 3)
        self.assertGreaterEqual(end, 0)
        self.assertLess(end, self.segmentation.wrist_marker.shape[-1])


if __name__ == "__main__":
    unittest.main()
