import unittest

import numpy as np

from pipeline.cli import FRAME_COUNTS
from pipeline.media import GRIDS, map_prior, tile_geometry


class UhdGridTest(unittest.TestCase):
    def test_both_grids_are_fully_covered_by_28_tiles(self):
        for width, height in GRIDS:
            xs, ys, weight, norm = tile_geometry(width, height)
            self.assertEqual(len(xs) * len(ys), 28)
            self.assertEqual((xs[-1] + 1024, ys[-1] + 1024), (width, height))
            self.assertEqual(norm.shape, (height, width))
            self.assertGreater(float(norm.min()), 0)
        with self.assertRaises(ValueError):
            tile_geometry(1920, 1080)

    def test_prior_maps_its_picture_rows_onto_each_grid(self):
        prior = np.zeros((1088, 1920), np.float32)
        for (width, height), (top, bottom) in GRIDS.items():
            prior[:] = 0
            prior[top:bottom, :] = 1  # picture rows only; padding stays 0
            mapped = map_prior(prior, (width, height))
            self.assertEqual(mapped.shape, (height, width))
            self.assertEqual(float(mapped.min()), 1.0)

    def test_frame_counts_fit_stride_32_tiles(self):
        self.assertEqual(FRAME_COUNTS, (65, 129))
        self.assertTrue(all((n - 1) % 32 == 0 for n in FRAME_COUNTS))


if __name__ == '__main__':
    unittest.main()
