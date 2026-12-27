"""Perspektif dönüşümünün ağ veya veri seti gerektirmeyen testleri."""
import unittest
from PIL import Image
from scanner import ordered_corners, rectify


class PerspectiveTests(unittest.TestCase):
    def test_rectangle(self):
        image = Image.new("RGB", (101, 81), (12, 34, 56))
        result = rectify(image, [(0, 0), (100, 0), (100, 80), (0, 80)])
        self.assertEqual(result.size, (100, 80))
        self.assertEqual(result.getpixel((30, 30)), (12, 34, 56))

    def test_reject_crossed(self):
        with self.assertRaises(ValueError):
            ordered_corners([(0, 0), (90, 70), (90, 0), (0, 70)], 100, 80)

    def test_reject_small_and_outside(self):
        for points in [[(0, 0), (1, 0), (1, 1), (0, 1)],
                       [(0, 0), (101, 0), (90, 70), (0, 70)]]:
            with self.assertRaises(ValueError):
                ordered_corners(points, 100, 80)


if __name__ == "__main__":
    unittest.main()
