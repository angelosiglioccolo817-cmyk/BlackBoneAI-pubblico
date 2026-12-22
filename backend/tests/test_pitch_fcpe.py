import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import pitch


class FcpePitchTests(unittest.TestCase):
    def setUp(self):
        pitch._fcpe_model = None

    def tearDown(self):
        pitch._fcpe_model = None

    def test_fcpe_uses_bundled_model_api_and_returns_mono_frames(self):
        with patch.object(pitch, "DEVICE", "cpu"):
            result = pitch._fcpe(np.zeros(16000, dtype=np.float32))

        self.assertEqual(result.ndim, 1)
        self.assertGreater(result.size, 0)
        self.assertTrue(np.isfinite(result).all())

    def test_fcpe_is_not_advertised_when_package_lacks_model_factory(self):
        with patch.dict(sys.modules, {"torchfcpe": object()}):
            self.assertNotIn("fcpe", pitch.available_methods())


if __name__ == "__main__":
    unittest.main()
