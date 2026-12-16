import unittest

import numpy as np

from pipeline.devail import PARAMS, devail_alpha


def scene():
    """Dark opaque hair block, a dark strand over sky, and a false veil over plain sky."""
    h, w = 256, 512
    sky = np.float32([.55, .70, .90]); hair = np.float32([.05, .06, .12])
    rgb = np.broadcast_to(sky, (h, w, 3)).copy()
    alpha = np.zeros((h, w), np.float32)
    rgb[:, :160] = hair; alpha[:, :160] = 1                     # opaque hair
    strand = np.float32(.4)
    rgb[:, 200:204] = strand * hair + (1 - strand) * sky        # true partial strand
    alpha[:, 200:204] = strand
    alpha[:, 260:340] = .3                                      # veil: coverage over pure sky
    fg = np.broadcast_to(hair, (h, w, 3)).copy()
    fg[:, 260:340] = sky                                        # ML F takes the sky colour in the veil
    return rgb, alpha, fg


class DevailTest(unittest.TestCase):
    def test_lowers_veil_keeps_strand_and_opaque(self):
        rgb, alpha, fg = scene()
        new, stats = devail_alpha(rgb, alpha, fg, PARAMS)
        self.assertEqual(new.dtype, np.float32)
        self.assertTrue((new <= alpha).all())
        self.assertLess(float(new[:, 270:330].max()), .05)        # veil removed
        self.assertTrue(np.array_equal(new[:, :150], alpha[:, :150]))  # opaque hair bit-identical
        self.assertGreater(float(new[:, 200:204].min()), .35)     # strand coverage kept
        self.assertGreater(stats['pixels_lowered_over_0.02'], 0)

    def test_textured_background_is_left_alone(self):
        rgb, alpha, fg = scene()
        rng = np.random.default_rng(0)
        noise = rng.normal(0, .12, rgb.shape[:2])[..., None].astype(np.float32)
        noise = np.repeat(np.kron(noise[::8, ::8], np.ones((8, 8, 1), np.float32)), 1, 2)
        rgb[:, 160:] = np.clip(rgb[:, 160:] + noise[:, 160:], 0, 1)   # foam / foliage: background colour unknowable
        new, _ = devail_alpha(rgb, alpha, fg, PARAMS)
        self.assertTrue(np.allclose(new[:, 260:340], alpha[:, 260:340], atol=.02))

    def test_indistinct_colours_are_left_alone(self):
        rgb, alpha, fg = scene()
        rgb[:] = .8; fg[:] = .8                                   # foreground equals background: no evidence
        new, _ = devail_alpha(rgb, alpha, fg, PARAMS)
        self.assertTrue(np.array_equal(new, alpha))


    def test_blown_out_blob_follows_prior(self):
        h, w = 256, 512
        sky = np.float32([.97, .97, .97]); blonde = np.float32([.95, .94, .90])   # backlit blonde vs blown sky
        rgb = np.broadcast_to(sky, (h, w, 3)).copy(); rgb[:, :160] = blonde
        alpha = np.zeros((h, w), np.float32); alpha[:, :160] = 1
        alpha[:, 260:340] = .5                                    # ViTMatte blob over white sky
        alpha[:, 200:204] = .4                                    # a strand the prior also sees
        fg = np.broadcast_to(blonde, (h, w, 3)).copy()
        prior = np.zeros((h, w), np.float32); prior[:, :160] = 1; prior[:, 200:204] = .6
        new, stats = devail_alpha(rgb, alpha, fg, PARAMS, prior)
        self.assertTrue((new <= alpha).all())
        self.assertLess(float(new[:, 270:330].max()), .05)        # blob follows the prior
        self.assertTrue(np.array_equal(new[:, :150], alpha[:, :150]))
        self.assertTrue(np.allclose(new[:, 200:204], alpha[:, 200:204]))  # prior >= A: unchanged
        self.assertGreater(stats['prior_branch_pixels_over_0.02'], 0)
        new_none, _ = devail_alpha(rgb, alpha, fg, PARAMS)
        self.assertTrue(np.array_equal(new_none, alpha))           # colour alone cannot decide here

    def test_prior_ignored_when_background_not_blown_out(self):
        rgb, alpha, fg = scene()
        prior = np.zeros_like(alpha); prior[:, :160] = 1          # prior misses the strand
        with_prior, _ = devail_alpha(rgb, alpha, fg, PARAMS, prior)
        without, _ = devail_alpha(rgb, alpha, fg, PARAMS)
        self.assertTrue(np.array_equal(with_prior, without))
        dark = np.full_like(rgb, .3); fgd = np.full_like(fg, .3)  # ambiguous but dark: no prior override
        new, _ = devail_alpha(dark, alpha, fgd, PARAMS, prior)
        self.assertTrue(np.array_equal(new, alpha))


if __name__ == '__main__':
    unittest.main()
