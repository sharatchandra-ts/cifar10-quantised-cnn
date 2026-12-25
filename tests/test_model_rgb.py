import unittest

import torch

from model import GoldenCNNModel
from utils.config import load_config


class RgbModelTests(unittest.TestCase):
    def test_rgb_input_reaches_classifier(self):
        model = GoldenCNNModel(load_config()).eval()

        self.assertEqual(model.input_channels, 3)
        self.assertEqual(model.conv_layers[0].in_channels, 3)
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (1, 10))


if __name__ == "__main__":
    unittest.main()
