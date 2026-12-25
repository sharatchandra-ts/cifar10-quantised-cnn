import unittest

import numpy as np

from scripts.integer_reference import (
    convolution_accumulator,
    integer_layer,
    pack_signed_int4,
    pack_weight_dprams,
    required_signed_bits,
    round_shift_ties_even,
    saturate_signed,
    worst_case_mac_abs,
)


class IntegerReferenceTests(unittest.TestCase):
    def test_signed_accumulator_saturates(self):
        values = np.array([-(1 << 23) - 1, -(1 << 23), (1 << 23) - 1, 1 << 23])
        result = saturate_signed(values, 24)
        np.testing.assert_array_equal(
            result, np.array([-(1 << 23), -(1 << 23), (1 << 23) - 1, (1 << 23) - 1])
        )

    def test_configured_mac_bound_fits_signed_24_bits(self):
        bound = worst_case_mac_abs(input_channels=64)
        self.assertEqual(bound, 589_824)
        self.assertEqual(required_signed_bits(bound), 21)
        self.assertLessEqual(required_signed_bits(bound), 24)

    def test_convolution_preserves_center_kernel_and_zero_pads(self):
        activations = np.arange(1, 17, dtype=np.int8).reshape(1, 4, 4)
        weights = np.zeros((1, 1, 3, 3), dtype=np.int8)
        weights[0, 0, 1, 1] = 1
        result = convolution_accumulator(activations, weights)
        np.testing.assert_array_equal(result[0], activations[0])

    def test_integer_layer_applies_post_pool_bias_then_relu(self):
        activations = np.arange(1, 17, dtype=np.int8).reshape(1, 4, 4)
        weights = np.zeros((1, 1, 3, 3), dtype=np.int8)
        weights[0, 0, 1, 1] = 1
        result = integer_layer(
            activations,
            weights,
            np.array([-17], dtype=np.int64),
            np.array([1 << 14], dtype=np.int16),
            frac_bits=16,
        )
        np.testing.assert_array_equal(result, np.array([[[0, 0], [0, 0]]], dtype=np.int8))

        positive = integer_layer(
            activations,
            weights,
            np.array([1], dtype=np.int64),
            np.array([1 << 14], dtype=np.int16),
            frac_bits=16,
        )
        np.testing.assert_array_equal(
            positive, np.array([[[2, 2], [4, 4]]], dtype=np.int8)
        )

    def test_bias_addition_saturates_instead_of_wrapping(self):
        activations = np.zeros((1, 4, 4), dtype=np.int8)
        weights = np.zeros((1, 1, 3, 3), dtype=np.int8)
        multiplier = np.array([1], dtype=np.int16)
        positive_overflow = integer_layer(
            activations,
            weights,
            np.array([1 << 23], dtype=np.int64),
            multiplier,
            frac_bits=0,
        )
        negative_overflow = integer_layer(
            activations,
            weights,
            np.array([-(1 << 23) - 1], dtype=np.int64),
            multiplier,
            frac_bits=0,
        )
        self.assertTrue(np.all(positive_overflow == 127))
        self.assertTrue(np.all(negative_overflow == 0))

    def test_rounding_is_nearest_ties_to_even(self):
        values = np.array([1, 3, 5, 7, -1, -3, -5, -7], dtype=np.int64)
        result = round_shift_ties_even(values, 1)
        np.testing.assert_array_equal(result, np.array([0, 2, 2, 4, 0, -2, -2, -4]))

    def test_int4_nibble_order_and_loader_padding(self):
        self.assertEqual(pack_signed_int4(np.array([-8, -1, 0, 7])), b"\xf8\x70")
        ordered_weights = np.zeros((2, 1, 3, 3), dtype=np.int8)
        ordered_weights[0, 0] = np.array(
            [[-8, -1, 0], [1, 2, 3], [4, 5, 6]], dtype=np.int8
        )
        ordered_ram1, ordered_ram2 = pack_weight_dprams(
            ordered_weights, tile_start=0, tile_size=2
        )
        self.assertEqual(ordered_ram1[:2], [0x543210F8, 0x00000006])
        self.assertEqual(ordered_ram2, [0, 0])

        weights = np.zeros((64, 1, 3, 3), dtype=np.int8)
        first_tile, _ = pack_weight_dprams(weights, tile_start=0, tile_size=52)
        second_tile, _ = pack_weight_dprams(weights, tile_start=52, tile_size=52)
        self.assertEqual(len(first_tile), 30)
        self.assertEqual(len(second_tile), 7)

        layer_one = np.zeros((16, 3, 3, 3), dtype=np.int8)
        layer_one_ram1, layer_one_ram2 = pack_weight_dprams(
            layer_one, tile_start=0, tile_size=52
        )
        self.assertEqual(len(layer_one_ram1), 27)
        self.assertEqual(len(layer_one_ram2), 27)
        self.assertEqual(len(layer_one_ram1) // 3, 9)


if __name__ == "__main__":
    unittest.main()
