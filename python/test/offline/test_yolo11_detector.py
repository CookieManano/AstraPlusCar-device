"""Pure pre/post-processing checks for the YOLO11 ACL detector (no NPU)."""
import unittest

import numpy as np

from yolo11_detector import decode, letterbox, preprocess


class TestYolo11Preprocess(unittest.TestCase):
    def test_landscape_frame_is_centred_letterbox(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        padded, gain, pad = letterbox(frame)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(gain, 0.5)
        self.assertEqual(pad, (0, 140))

    def test_portrait_frame_is_centred_letterbox(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        padded, gain, pad = letterbox(frame)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertEqual(gain, 1)
        self.assertEqual(pad, (0, 80))
        self.assertTrue(np.all(padded[0] == 114))

    def test_preprocess_is_rgb_nchw_float_zero_one(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :] = (0, 0, 255)  # BGR red
        tensor, _, _ = preprocess(frame)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(float(tensor.max()), 1.0)
        self.assertEqual(float(tensor[0, 0, 320, 320]), 1.0)
        self.assertEqual(float(tensor[0, 1, 320, 320]), 0.0)
        self.assertEqual(float(tensor[0, 2, 320, 320]), 0.0)

    def test_invalid_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            letterbox(np.zeros((10, 10), dtype=np.uint8))


class TestYolo11Decode(unittest.TestCase):
    def make_output(self, entries):
        output = np.zeros((1, 84, 3), dtype=np.float32)
        for anchor, (class_id, confidence, box) in enumerate(entries):
            output[0, :4, anchor] = box
            output[0, 4 + class_id, anchor] = confidence
        return output

    def test_decode_maps_boxes_back_and_filters_to_person(self):
        output = self.make_output([
            (0, 0.90, (320, 320, 100, 200)),
            (1, 0.95, (100, 100, 40, 40)),
            (0, 0.20, (400, 400, 20, 20)),
        ])
        boxes = decode(output, 0.35, 0.45, [0], (720, 1280, 3), 0.5, (0, 140))
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2, confidence, class_id = boxes[0]
        self.assertEqual(class_id, 0)
        self.assertAlmostEqual(confidence, 0.90, places=5)
        self.assertEqual((x1, y1, x2, y2), (540.0, 160.0, 740.0, 560.0))

    def test_decode_without_filter_keeps_all_classes(self):
        output = self.make_output([
            (0, 0.90, (320, 320, 100, 200)),
            (1, 0.95, (400, 400, 60, 80)),
            (0, 0.20, (400, 400, 20, 20)),
        ])
        boxes = decode(output, 0.35, 0.45, None, (720, 1280, 3), 0.5, (0, 140))
        self.assertEqual({entry[5] for entry in boxes}, {0, 1})
        self.assertEqual(len(boxes), 2)

    def test_nms_suppresses_duplicate_person_boxes(self):
        output = self.make_output([
            (0, 0.90, (320, 320, 100, 200)),
            (0, 0.80, (322, 321, 100, 200)),
            (0, 0.10, (400, 400, 20, 20)),
        ])
        boxes = decode(output, 0.35, 0.45, [0], (720, 1280, 3), 0.5, (0, 140))
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0][4], 0.9, places=5)

    def test_empty_result_for_low_confidence(self):
        output = self.make_output([(0, 0.10, (320, 320, 100, 200))])
        self.assertEqual(decode(output, 0.35, 0.45, [0], (720, 1280, 3), 0.5, (0, 140)), [])

    def test_out_of_range_class_filter_is_rejected(self):
        output = self.make_output([(0, 0.90, (320, 320, 100, 200))])
        with self.assertRaises(ValueError):
            decode(output, 0.35, 0.45, [80], (720, 1280, 3), 0.5, (0, 140))


if __name__ == '__main__':
    unittest.main()
