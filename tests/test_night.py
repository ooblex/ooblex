"""Run with OOBLEX_TEST_GL=1 on a machine with an OpenGL 3.3 context."""

import os
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("OOBLEX_TEST_GL") == "1", "optional OpenGL test")
class NightTest(unittest.TestCase):
    def test_denoise_motion_and_resize(self):
        from ooblex.night import Night

        night = Night()
        rng = np.random.default_rng(20)
        for shape in [(180, 320, 3), (360, 640, 3)]:
            for _ in range(6):
                noisy = rng.integers(16, 48, size=shape, dtype=np.uint8)
                enhanced = night(noisy)
            self.assertEqual(enhanced.shape, shape)
            self.assertGreater(enhanced.mean(), 75)
            self.assertLess(enhanced.std(), noisy.std())
            # A sudden jump to white should discard the dark history.
            self.assertGreater(night(np.full(shape, 255, np.uint8)).min(), 250)
