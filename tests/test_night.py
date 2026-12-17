"""Run with OOBLEX_TEST_GL=1 on a machine with an OpenGL 3.3 context."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np


@unittest.skipUnless(os.getenv("OOBLEX_TEST_GL") == "1", "optional OpenGL test")
class NightTest(unittest.TestCase):
    def test_reuse_on_new_worker(self):
        from ooblex.night import Night

        night = Night()
        frame = np.full((90, 160, 3), 100, np.uint8)
        for _ in range(2):
            with ThreadPoolExecutor(max_workers=1) as worker:
                enhanced = worker.submit(night, frame).result()
            self.assertAlmostEqual(enhanced.mean(), 184, delta=1)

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
