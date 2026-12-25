"""Bit-exact integer operators shared by hardware export and verification."""

from __future__ import annotations

import numpy as np


def signed_limits(bits: int) -> tuple[int, int]:
    if bits < 2:
        raise ValueError("signed integer width must be at least 2 bits")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def saturate_signed(values: np.ndarray, bits: int) -> np.ndarray:
    low, high = signed_limits(bits)
    return np.clip(values, low, high)


def worst_case_mac_abs(
    input_channels: int, activation_bits: int = 8, weight_bits: int = 4, kernel_size: int = 3
) -> int:
    if input_channels <= 0 or kernel_size <= 0:
        raise ValueError("input_channels and kernel_size must be positive")
    if activation_bits < 2 or weight_bits < 2:
        raise ValueError("signed activation and weight widths must be at least 2 bits")
    activation_abs = 1 << (activation_bits - 1)
    weight_abs = 1 << (weight_bits - 1)
    return input_channels * kernel_size * kernel_size * activation_abs * weight_abs


def required_signed_bits(max_abs: int) -> int:
    if max_abs < 0:
        raise ValueError("max_abs must be non-negative")
    return max_abs.bit_length() + 1


def round_shift_ties_even(values: np.ndarray, shift: int) -> np.ndarray:
    """Arithmetic right shift with round-to-nearest, ties-to-even."""
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if shift == 0:
        return values

    divisor = 1 << shift
    half = divisor >> 1
    quotient = np.floor_divide(values, divisor)
    remainder = values - quotient * divisor
    round_up = (remainder > half) | (
        (remainder == half) & ((quotient & 1) != 0)
    )
    return quotient + round_up.astype(np.int64)


def convolution_accumulator(
    activations: np.ndarray,
    weights: np.ndarray,
    accumulator_bits: int = 24,
) -> np.ndarray:
    """Compute NCHW-free single-image convolution MAC sums with zero padding."""
    if activations.ndim != 3 or weights.ndim != 4:
        raise ValueError("expected activations [Ci,H,W] and weights [Co,Ci,Kh,Kw]")
    if not np.issubdtype(activations.dtype, np.integer) or not np.issubdtype(
        weights.dtype, np.integer
    ):
        raise TypeError("activations and weights must contain integer codes")
    if np.any(activations < -128) or np.any(activations > 127):
        raise ValueError("activation code does not fit signed INT8")
    if np.any(weights < -8) or np.any(weights > 7):
        raise ValueError("weight code does not fit signed INT4")
    if activations.shape[0] != weights.shape[1]:
        raise ValueError("activation and weight input-channel counts do not match")
    if weights.shape[2] != weights.shape[3]:
        raise ValueError("only square convolution kernels are supported")
    if weights.shape[2] % 2 == 0:
        raise ValueError("same-size convolution requires an odd kernel")

    channels, height, width = activations.shape
    out_channels, _, kernel_h, kernel_w = weights.shape
    pad_h, pad_w = kernel_h // 2, kernel_w // 2
    padded = np.pad(
        activations.astype(np.int64, copy=False),
        ((0, 0), (pad_h, pad_h), (pad_w, pad_w)),
    )
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_h, kernel_w), axis=(1, 2)
    )
    positions = windows.transpose(1, 2, 0, 3, 4).reshape(
        height, width, channels * kernel_h * kernel_w
    )
    flattened_weights = weights.astype(np.int64, copy=False).reshape(
        out_channels, -1
    )
    accumulator = np.einsum(
        "hwk,ok->ohw", positions, flattened_weights, dtype=np.int64, optimize=True
    )
    return saturate_signed(accumulator, accumulator_bits)


def max_pool_2x2(values: np.ndarray) -> np.ndarray:
    if values.ndim != 3:
        raise ValueError("expected a [C,H,W] tensor")
    channels, height, width = values.shape
    if height % 2 or width % 2:
        raise ValueError("2x2 max-pooling requires even spatial dimensions")
    return values.reshape(channels, height // 2, 2, width // 2, 2).max(
        axis=(2, 4)
    )


def integer_layer(
    activations: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    multiplier: np.ndarray,
    frac_bits: int,
    accumulator_bits: int = 24,
) -> np.ndarray:
    """MAC, max-pool, bias, saturate, ReLU, then requantize to signed INT8."""
    out_channels = weights.shape[0]
    if bias.shape != (out_channels,) or multiplier.shape != (out_channels,):
        raise ValueError("bias and multiplier must have one value per output channel")
    mac = convolution_accumulator(activations, weights, accumulator_bits)
    pooled = max_pool_2x2(mac)
    biased = saturate_signed(
        pooled + bias.astype(np.int64).reshape(-1, 1, 1), accumulator_bits
    )
    relu = np.maximum(biased, 0)
    scaled = round_shift_ties_even(
        relu * multiplier.astype(np.int64).reshape(-1, 1, 1), frac_bits
    )
    return np.clip(scaled, 0, 127).astype(np.int8)


def pack_signed_int4(values: np.ndarray) -> bytes:
    """Pack signed INT4 values, first value in each byte's low nibble."""
    flattened = values.astype(np.int16, copy=False).reshape(-1)
    if np.any(flattened < -8) or np.any(flattened > 7):
        raise ValueError("weight value does not fit signed INT4")
    packed = np.zeros((flattened.size + 1) // 2, dtype=np.uint8)
    packed |= (flattened[0::2] & 0xF).astype(np.uint8)
    odd = flattened[1::2]
    packed[: odd.size] |= ((odd & 0xF) << 4).astype(np.uint8)
    return packed.tobytes()


def pack_weight_dprams(
    weights: np.ndarray, tile_start: int, tile_size: int
) -> tuple[list[int], list[int]]:
    """Pack one output tile into the loader's two per-channel DPRAM streams."""
    out_channels, in_channels, kernel_h, kernel_w = weights.shape
    if kernel_h != 3 or kernel_w != 3:
        raise ValueError("the hardware loader requires 3x3 kernels")
    if tile_start < 0 or tile_size <= 0 or tile_size % 2:
        raise ValueError(
            "tile_start must be non-negative and tile_size must be positive even"
        )
    active = min(tile_size, out_channels - tile_start)
    if active <= 0 or active % 2:
        raise ValueError("each tile must contain a positive even filter count")
    half = active // 2
    ram_words: tuple[list[int], list[int]] = ([], [])

    for channel in range(in_channels):
        for ram, first, count in (
            (0, tile_start, half),
            (1, tile_start + half, active - half),
        ):
            kernels = weights[first : first + count, channel].reshape(-1)
            packed = bytearray(pack_signed_int4(kernels))
            if len(kernels) % 2:
                packed[-1] &= 0x0F
            while len(packed) % 4:
                packed.append(0)
            for offset in range(0, len(packed), 4):
                word_bytes = packed[offset : offset + 4]
                word = sum(int(value) << (8 * index) for index, value in enumerate(word_bytes))
                ram_words[ram].append(word)
    return ram_words
