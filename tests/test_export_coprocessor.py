import unittest

import numpy as np
import torch
import torch.nn.functional as F

from data_loader import RGB_MEAN, RGB_STD
from model import GoldenCNNModel
from scripts.export_coprocessor import (
    FLASH_EXPECTED_LABELS_OFFSET,
    FLASH_FC_OFFSET,
    FLASH_TEST_IMAGE_OFFSET,
    TEST_IMAGE_BYTES,
    TEST_IMAGE_COUNT,
    TEST_IMAGES_PER_CLASS,
    balanced_test_indices,
    _fold_conv_bn,
    _pack_rgb_image,
    build_weight_dprams,
)
from utils.config import load_config


class CoprocessorExportTests(unittest.TestCase):
    def test_test_images_are_balanced_and_fit_flash_layout(self):
        self.assertEqual(TEST_IMAGE_COUNT, 1000)
        self.assertEqual(TEST_IMAGES_PER_CLASS, 100)
        self.assertEqual(TEST_IMAGE_BYTES, 3072)
        self.assertEqual(FLASH_TEST_IMAGE_OFFSET, 0x8000)
        self.assertEqual(FLASH_FC_OFFSET, 0x2F6000)
        self.assertEqual(FLASH_EXPECTED_LABELS_OFFSET, 0x2F62A8)
        self.assertEqual(FLASH_EXPECTED_LABELS_OFFSET + TEST_IMAGE_COUNT * 4, 0x2F7248)
        targets = [label for _ in range(120) for label in range(10)]
        selected = balanced_test_indices(targets)
        self.assertEqual(len(selected), TEST_IMAGE_COUNT)
        self.assertEqual(
            [targets[index] for index in selected[:20]],
            list(range(10)) * 2,
        )
        self.assertEqual(
            [sum(targets[index] == label for index in selected) for label in range(10)],
            [TEST_IMAGES_PER_CLASS] * 10,
        )

    def test_first_layer_fold_matches_zero_padded_rgb_input(self):
        torch.manual_seed(7)
        model = GoldenCNNModel(load_config()).eval()
        rgb = np.random.default_rng(7).integers(
            0, 256, size=(1, 32, 32, 3), dtype=np.uint8
        )
        weights, biases = _fold_conv_bn(
            model, np.asarray(RGB_MEAN), np.asarray(RGB_STD)
        )[0]
        raw = torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy()).float()
        expected = model.bn_layers[0](model.conv_layers[0](raw / 255.0))
        actual = F.conv2d(
            raw,
            torch.from_numpy(weights.astype(np.float32)),
            torch.from_numpy(biases.astype(np.float32)),
            padding=1,
        )

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_rgb_image_is_planar_and_left_pixel_is_msb(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[0, 0] = [0x12, 0x34, 0x56]
        image[0, 1] = [0x78, 0x9A, 0xBC]

        words = _pack_rgb_image(image)

        self.assertEqual(len(words), 768)
        self.assertEqual(words[:2], [0x12780000, 0])
        self.assertEqual(words[256:258], [0x349A0000, 0])
        self.assertEqual(words[512:514], [0x56BC0000, 0])

    def test_four_layer_blobs_fit_banks_and_have_expected_starts(self):
        channels = [(16, 3), (32, 16), (64, 32), (64, 64)]
        layer_data = [
            {
                "weights": np.zeros((out_ch, in_ch, 3, 3), dtype=np.int8),
                "bias": np.zeros(out_ch, dtype=np.int64),
                "scale_shift": [(1, 0)] * out_ch,
            }
            for out_ch, in_ch in channels
        ]

        bank0, bank1, layouts = build_weight_dprams(
            layer_data,
            [32, 16, 8, 4],
            [3, 16, 32, 64],
            [16, 32, 64, 64],
        )

        self.assertEqual(len(bank0), 4096)
        self.assertEqual(len(bank1), 4096)
        self.assertEqual(
            [layer["blob_word"] for layer in layouts], [0, 67, 395, 1619]
        )
        self.assertEqual(
            [layer["scale_table_word"] for layer in layouts],
            [35, 363, 1555, 3931],
        )
        self.assertEqual(
            [layer["weights_words_per_bank"] for layer in layouts],
            [27, 288, 1152, 2304],
        )
        self.assertEqual(
            [layer["header_byte_address"] for layer in layouts],
            [16000, 16044, 16088, 16132],
        )
        self.assertEqual(bank0[7], 0x1D)
        self.assertEqual(bank1[7], 0x1D)
        self.assertEqual(
            bank0[4000:4011], [0, 0xC00, 0, 8, 8, 0x1B, 32, 3, 16, 0x1D, 0]
        )
        self.assertEqual(
            bank0[4011:4022],
            [0xC00, 0x1C00, 0, 0x4B, 0x4B, 0x120, 16, 16, 32, 0x1D, 0],
        )
        self.assertEqual(
            bank0[4022:4033],
            [0x1C00, 0x2400, 0, 0x193, 0x193, 0x480, 8, 32, 64, 0x1D, 0],
        )
        self.assertEqual(
            bank0[4033:4044],
            [0x2400, 0x2800, 0, 0x65B, 0x65B, 0x900, 4, 64, 64, 0x1D, 0],
        )
        self.assertEqual(bank1[4000:4044], [0] * 44)


if __name__ == "__main__":
    unittest.main()
