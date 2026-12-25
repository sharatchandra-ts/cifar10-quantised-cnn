"""Export an RGB CIFAR-10 model for the CNN_CONV coprocessor."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from data_loader import RGB_MEAN, RGB_STD
from model import GoldenCNNModel
from quant import QuantBits, convert_qat, prepare_qat
from scripts.integer_reference import pack_weight_dprams
from utils.config import load_config

WORD_BYTES = 4
WEIGHT_DPRAM_WORDS = 4096
MAX_PASS_FILTERS = 32
LEGACY_HEADER_WORDS = 8
COPROCESSOR_HEADER_WORDS = 11
COPROCESSOR_HEADER_BASE_WORD = 4000
FLAGS_MAXPOOL_RELU_SCALE_QUANTIZE = 0x1D

INPUT_WORD_BASES = (0, 768, 1792, 2304)
OUTPUT_WORD_BASES = (768, 1792, 2304, 2560)

FLASH_BUNDLE_BASE = 0x10000
FLASH_WEIGHT0_OFFSET = 0
FLASH_WEIGHT1_OFFSET = WEIGHT_DPRAM_WORDS * WORD_BYTES
FLASH_TEST_IMAGE_OFFSET = 2 * WEIGHT_DPRAM_WORDS * WORD_BYTES
TEST_CLASS_COUNT = 10
TEST_IMAGES_PER_CLASS = 100
TEST_IMAGE_COUNT = TEST_CLASS_COUNT * TEST_IMAGES_PER_CLASS
TEST_IMAGE_WORDS = 768
TEST_IMAGE_BYTES = TEST_IMAGE_WORDS * WORD_BYTES
FLASH_FC_OFFSET = (
    FLASH_TEST_IMAGE_OFFSET + TEST_IMAGE_COUNT * TEST_IMAGE_BYTES
)
FC_WEIGHT_COUNT = 10 * 64
FC_BIAS_COUNT = 10
FLASH_EXPECTED_LABELS_OFFSET = (
    FLASH_FC_OFFSET + FC_WEIGHT_COUNT + FC_BIAS_COUNT * 4
)


def balanced_test_indices(targets: list[int]) -> list[int]:
    indices_by_class = [[] for _ in range(TEST_CLASS_COUNT)]
    for index, label in enumerate(targets):
        if 0 <= label < TEST_CLASS_COUNT:
            indices_by_class[label].append(index)
    if any(len(indices) < TEST_IMAGES_PER_CLASS for indices in indices_by_class):
        raise ValueError("CIFAR-10 test set needs 100 samples per class")
    return [
        indices_by_class[class_index][sample_index]
        for sample_index in range(TEST_IMAGES_PER_CLASS)
        for class_index in range(TEST_CLASS_COUNT)
    ]


def _fold_conv_bn(
    model: GoldenCNNModel, mean: np.ndarray, std: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for index, conv in enumerate(model.conv_layers):
        weight = conv.weight.detach().cpu().numpy().astype(np.float64)
        if model.use_bn:
            bn = model.bn_layers[index]
            scale = bn.weight.detach().cpu().numpy() / np.sqrt(
                bn.running_var.detach().cpu().numpy() + bn.eps
            )
            bias = bn.bias.detach().cpu().numpy() - (
                bn.running_mean.detach().cpu().numpy() * scale
            )
            weight = weight * scale[:, None, None, None]
        else:
            bias = (
                conv.bias.detach().cpu().numpy().astype(np.float64)
                if conv.bias is not None
                else np.zeros(weight.shape[0], dtype=np.float64)
            )

        if index == 0:
            original_weight = weight.copy()
            weight = weight / (255.0 * std[None, :, None, None])
            bias = bias - np.sum(
                original_weight
                * (mean / std)[None, :, None, None],
                axis=(1, 2, 3),
            )
        layers.append((weight, bias.astype(np.float64)))
    return layers


def _quantize_int4(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales = np.max(np.abs(weights), axis=(1, 2, 3)) / 7.0
    scales = np.where(scales > 0, scales, 1.0)
    quantized = np.rint(weights / scales[:, None, None, None])
    quantized = np.clip(quantized, -8, 7).astype(np.int8)
    return quantized, scales


def _calibrate_output_scales(
    layers: list[tuple[np.ndarray, np.ndarray]],
    quantized_weights: list[np.ndarray],
    weight_scales: list[np.ndarray],
    calibration_images: np.ndarray,
    device: torch.device,
) -> list[float]:
    activations = torch.from_numpy(calibration_images.astype(np.float32)).to(device)
    input_scale = 1.0
    output_scales: list[float] = []

    for weights, biases, qweights, wscales in zip(
        (layer[0] for layer in layers),
        (layer[1] for layer in layers),
        quantized_weights,
        weight_scales,
        strict=True,
    ):
        effective_weights = torch.from_numpy(
            (qweights.astype(np.float32) * wscales[:, None, None, None]).astype(
                np.float32
            )
        ).to(device)
        effective_bias = torch.from_numpy(biases.astype(np.float32)).to(device)
        activations = activations * input_scale
        activations = F.conv2d(
            activations, effective_weights, effective_bias, padding=1
        )
        activations = F.max_pool2d(F.relu(activations), kernel_size=2, stride=2)
        maximum = float(activations.max().item())
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("calibration produced an empty or invalid activation range")
        input_scale = maximum / 255.0
        output_scales.append(input_scale)
        activations = torch.round(activations / input_scale).clamp(0, 255)
    return output_scales


def _multiplier(ratio: float) -> tuple[int, int]:
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError(f"invalid requantization multiplier: {ratio}")
    if ratio == 0:
        return 0, 0
    if ratio > 65535:
        raise ValueError(f"requantization multiplier is too large: {ratio}")

    shift = min(63, int(math.floor(math.log2(65535.0 / ratio))))
    multiplier = int(round(ratio * (1 << shift)))
    while multiplier > 65535 and shift:
        shift -= 1
        multiplier = int(round(ratio * (1 << shift)))
    if multiplier < 1:
        raise ValueError(f"requantization multiplier underflows 16 bits: {ratio}")
    return multiplier, shift


def _quantize_layer_parameters(
    layers: list[tuple[np.ndarray, np.ndarray]],
    quantized_weights: list[np.ndarray],
    weight_scales: list[np.ndarray],
    output_scales: list[float],
) -> list[dict[str, Any]]:
    layer_data: list[dict[str, Any]] = []
    input_scale = 1.0
    for index, ((_, float_bias), qweights, wscales, output_scale) in enumerate(
        zip(layers, quantized_weights, weight_scales, output_scales, strict=True)
    ):
        bias_codes = np.rint(float_bias / (input_scale * wscales)).astype(np.int64)
        if np.any(bias_codes < -(1 << 23)) or np.any(bias_codes >= (1 << 23)):
            raise ValueError(f"layer {index + 1} bias exceeds signed 24-bit table range")
        scales_and_shifts = [
            _multiplier(float(input_scale * wscales[channel] / output_scale))
            for channel in range(len(wscales))
        ]
        layer_data.append(
            {
                "weights": qweights,
                "bias": bias_codes,
                "scale_shift": scales_and_shifts,
                "input_scale": input_scale,
                "output_scale": output_scale,
            }
        )
        input_scale = output_scale
    return layer_data


def _signed24(value: int) -> int:
    return value & 0xFFFFFF


def build_weight_dprams(
    layer_data: list[dict[str, Any]],
    image_sizes: list[int],
    input_channels: list[int],
    output_channels: list[int],
) -> tuple[list[int], list[int], list[dict[str, int]]]:
    if not (
        len(layer_data)
        == len(image_sizes)
        == len(input_channels)
        == len(output_channels)
    ):
        raise ValueError("layer metadata lengths do not match")

    banks: tuple[list[int], list[int]] = ([], [])
    layouts: list[dict[str, int]] = []
    image_base = INPUT_WORD_BASES[0]

    for index, layer in enumerate(layer_data):
        if output_channels[index] not in (16, 32, 64):
            raise ValueError("CNN_CONV supports 16, 32, or 64 output channels")
        if input_channels[index] not in (1, 3, 16, 32, 64):
            raise ValueError("CNN_CONV input channel count is unsupported")
        if image_base != INPUT_WORD_BASES[index]:
            raise ValueError("configured data DPRAM layout does not match model topology")

        blob_base = len(banks[0])
        pass_streams: list[tuple[list[int], list[int]]] = []
        pass_filter_counts: list[int] = []
        pass_count = (output_channels[index] + MAX_PASS_FILTERS - 1) // MAX_PASS_FILTERS
        for pass_index in range(pass_count):
            tile_start = pass_index * MAX_PASS_FILTERS
            active_filters = min(
                MAX_PASS_FILTERS, output_channels[index] - tile_start
            )
            if active_filters % 2:
                raise ValueError("weight loader requires an even filter count per pass")
            pass_streams.append(
                pack_weight_dprams(
                    layer["weights"], tile_start=tile_start, tile_size=MAX_PASS_FILTERS
                )
            )
            pass_filter_counts.append(active_filters)

        weight_words = sum(len(stream[0]) for stream in pass_streams)
        if any(len(stream[0]) != len(stream[1]) for stream in pass_streams):
            raise ValueError("weight DPRAM streams have different lengths")
        weight_base_word = blob_base + LEGACY_HEADER_WORDS
        table_base = weight_base_word + weight_words
        header = [
            image_base,
            OUTPUT_WORD_BASES[index],
            0,
            table_base,
            image_sizes[index],
            input_channels[index],
            output_channels[index],
            FLAGS_MAXPOOL_RELU_SCALE_QUANTIZE,
        ]
        banks[0].extend(header)
        banks[1].extend(header)
        for stream0, stream1 in pass_streams:
            banks[0].extend(stream0)
            banks[1].extend(stream1)

        for pass_index, active_filters in enumerate(pass_filter_counts):
            half1 = (active_filters + 1) // 2
            half2 = active_filters // 2
            for bank_index, first_filter, count in (
                (0, pass_index * MAX_PASS_FILTERS, half1),
                (1, pass_index * MAX_PASS_FILTERS + half1, half2),
            ):
                for mac_index in range(16):
                    filter_index = first_filter + mac_index
                    if mac_index < count:
                        bias = int(layer["bias"][filter_index])
                        multiplier, shift = layer["scale_shift"][filter_index]
                    else:
                        bias, multiplier, shift = 0, 0, 0
                    banks[bank_index].append(_signed24(bias))
                    banks[bank_index].append((shift << 16) | multiplier)

        layouts.append(
            {
                "blob_word": blob_base,
                "weight_base_word": weight_base_word,
                "scale_table_word": table_base,
                "table_offset_words": table_base - weight_base_word,
                "image_base_word": image_base,
                "store_base_word": OUTPUT_WORD_BASES[index],
                "weights_words_per_bank": weight_words,
                "passes": pass_count,
                "header_word": COPROCESSOR_HEADER_BASE_WORD
                + index * COPROCESSOR_HEADER_WORDS,
                "header_byte_address": (
                    COPROCESSOR_HEADER_BASE_WORD
                    + index * COPROCESSOR_HEADER_WORDS
                )
                * WORD_BYTES,
            }
        )
        image_base = OUTPUT_WORD_BASES[index]

    header_end = (
        COPROCESSOR_HEADER_BASE_WORD
        + len(layouts) * COPROCESSOR_HEADER_WORDS
    )
    weight_data_words = max(map(len, banks))
    if weight_data_words > COPROCESSOR_HEADER_BASE_WORD:
        raise ValueError(
            f"weight data uses {weight_data_words} words; "
            f"coprocessor headers start at {COPROCESSOR_HEADER_BASE_WORD}"
        )
    if header_end > WEIGHT_DPRAM_WORDS:
        raise ValueError("coprocessor layer headers exceed weight DPRAM capacity")
    banks[0].extend([0] * (COPROCESSOR_HEADER_BASE_WORD - len(banks[0])))
    for index, layout in enumerate(layouts):
        header = [
            INPUT_WORD_BASES[index] * WORD_BYTES,
            OUTPUT_WORD_BASES[index] * WORD_BYTES,
            0,
            layout["weight_base_word"],
            layout["weight_base_word"],
            layout["table_offset_words"],
            image_sizes[index],
            input_channels[index],
            output_channels[index],
            FLAGS_MAXPOOL_RELU_SCALE_QUANTIZE,
            0,
        ]
        if len(header) != COPROCESSOR_HEADER_WORDS:
            raise ValueError("invalid CNN_CONV layer header length")
        banks[0].extend(header)

    for index, bank in enumerate(banks):
        if len(bank) > WEIGHT_DPRAM_WORDS:
            raise ValueError(
                f"weight DPRAM {index} needs {len(bank)} words; "
                f"capacity is {WEIGHT_DPRAM_WORDS}"
            )
        bank.extend([0] * (WEIGHT_DPRAM_WORDS - len(bank)))
    return banks[0], banks[1], layouts


def _convolution_accumulator(activations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    channels, height, width = activations.shape
    out_channels, weight_channels, kernel_h, kernel_w = weights.shape
    if channels != weight_channels or kernel_h != 3 or kernel_w != 3:
        raise ValueError("expected [Ci,H,W] activations and [Co,Ci,3,3] weights")
    padded = np.pad(
        activations.astype(np.int64),
        ((0, 0), (1, 1), (1, 1)),
        mode="constant",
    )
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (3, 3), axis=(1, 2)
    )
    positions = windows.transpose(1, 2, 0, 3, 4).reshape(
        height, width, channels * 9
    )
    flattened_weights = weights.astype(np.int64).reshape(out_channels, channels * 9)
    result = np.einsum(
        "hwk,ok->ohw", positions, flattened_weights, dtype=np.int64, optimize=True
    )
    return np.clip(result, -(1 << 23), (1 << 23) - 1)


def run_integer_cnn(
    rgb: np.ndarray,
    layer_data: list[dict[str, Any]],
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
    """Run the integer CNN and optionally return each block's uint8 output.

    Each saved activation is captured after convolution, max-pooling, bias,
    ReLU, and requantization. Its shape is [C, H, W] (channel-first).
    """
    if rgb.shape != (32, 32, 3) or rgb.dtype != np.uint8:
        raise ValueError("input image must be uint8 RGB with shape 32x32x3")

    activations = rgb.transpose(2, 0, 1).copy()
    layer_outputs: list[np.ndarray] = []

    for layer_index, layer in enumerate(layer_data, start=1):
        accumulators = _convolution_accumulator(activations, layer["weights"])
        pooled = accumulators.reshape(
            accumulators.shape[0],
            accumulators.shape[1] // 2, 2,
            accumulators.shape[2] // 2, 2,
        ).max(axis=(2, 4))
        biased = np.clip(
            pooled.astype(np.int64) + layer["bias"][:, None, None],
            -(1 << 23),
            (1 << 23) - 1,
        )
        relu = np.maximum(biased, 0)
        converted = np.empty_like(relu)

        for channel, (multiplier, shift) in enumerate(layer["scale_shift"]):
            scaled = relu[channel] * multiplier
            if shift:
                scaled = (scaled + (1 << (shift - 1))) >> shift
            converted[channel] = np.clip(scaled, 0, 255)

        activations = converted.astype(np.uint8)
        layer_outputs.append(activations.copy())
        print(
            f"Layer {layer_index} integer output: "
            f"shape={activations.shape}, dtype={activations.dtype}, "
            f"min={int(activations.min())}, max={int(activations.max())}"
        )

    if return_intermediates:
        return activations, layer_outputs
    return activations


def _pack_rgb_image(rgb: np.ndarray) -> list[int]:
    planar = rgb.transpose(2, 0, 1).reshape(3, -1)
    words: list[int] = []
    for channel in range(3):
        for offset in range(0, planar.shape[1], 4):
            pixels = planar[channel, offset : offset + 4]
            words.append(
                sum(int(pixel) << (24 - 8 * lane) for lane, pixel in enumerate(pixels))
            )
    return words


def _make_fc_data(model: GoldenCNNModel, output_scale: float) -> tuple[bytes, bytes]:
    if not model.use_gap:
        raise ValueError("firmware FC implementation requires the model's GAP head")
    classifier = model.classifier
    weights = classifier.weight.detach().cpu().numpy().astype(np.float64)
    biases = classifier.bias.detach().cpu().numpy().astype(np.float64)
    if weights.shape != (10, 64):
        raise ValueError(f"expected a 10x64 classifier, got {weights.shape}")

    weight_scale = max(float(np.max(np.abs(weights))) / 127.0, 1e-12)
    quantized = np.clip(np.rint(weights / weight_scale), -127, 127).astype(np.int8)
    bias_codes = np.rint(4.0 * biases / (output_scale * weight_scale)).astype(np.int64)
    if np.any(bias_codes < -(1 << 31)) or np.any(bias_codes >= (1 << 31)):
        raise ValueError("classifier bias exceeds signed 32-bit range")
    return quantized.tobytes(), bias_codes.astype("<i4").tobytes()


def _load_model_and_dataset(
    checkpoint: Path, data_root: Path, device: torch.device
) -> tuple[GoldenCNNModel, torchvision.datasets.CIFAR10]:
    config = load_config()
    if config.model.greyscale:
        raise ValueError("RGB export requires model.greyscale=false")
    if config.model.input_size != 32 or config.model.layer_depth != 4:
        raise ValueError("current coprocessor export supports four 32x32 convolution layers")
    if list(config.model.channels) != [16, 32, 64, 64]:
        raise ValueError("weight DPRAM layout requires channels [16, 32, 64, 64]")
    if config.model.negative_slope != 0:
        raise ValueError("CNN_CONV supports ReLU only; set negative_slope=0")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"trained QAT checkpoint not found: {checkpoint}")

    model = GoldenCNNModel(config)
    prepare_qat(model, QuantBits.INT4)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()
    convert_qat(model)
    model.to(device)

    dataset = torchvision.datasets.CIFAR10(
        root=str(data_root), train=False, download=True
    )
    return model, dataset


def export_bundle(
    checkpoint: Path,
    output_dir: Path,
    data_root: Path,
    calibration_count: int = 512,
) -> dict[str, Any]:
    if calibration_count < 1:
        raise ValueError("calibration_count must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dataset = _load_model_and_dataset(checkpoint, data_root, device)

    calibration_indices = np.linspace(
        0, len(dataset) - 1, num=min(calibration_count, len(dataset)), dtype=np.int64
    )
    calibration_rgb = np.stack(
        [np.asarray(dataset[int(index)][0], dtype=np.uint8) for index in calibration_indices]
    )
    test_indices = balanced_test_indices(dataset.targets)
    test_samples = [dataset[index] for index in test_indices]
    test_images = [
        np.asarray(image, dtype=np.uint8) for image, _ in test_samples
    ]
    test_labels = [int(label) for _, label in test_samples]
    sample_rgb = test_images[0]
    sample_label = test_labels[0]

    folded_layers = _fold_conv_bn(
        model, np.asarray(RGB_MEAN), np.asarray(RGB_STD)
    )
    quantized_weights: list[np.ndarray] = []
    weight_scales: list[np.ndarray] = []
    for weights, _ in folded_layers:
        quantized, scales = _quantize_int4(weights)
        quantized_weights.append(quantized)
        weight_scales.append(scales)

    calibration_nchw = calibration_rgb.transpose(0, 3, 1, 2)
    output_scales = _calibrate_output_scales(
        folded_layers,
        quantized_weights,
        weight_scales,
        calibration_nchw,
        device,
    )
    layer_data = _quantize_layer_parameters(
        folded_layers, quantized_weights, weight_scales, output_scales
    )

    config = load_config()
    image_sizes = [32, 16, 8, 4]
    input_channels = [3, *list(config.model.channels[:-1])]
    output_channels = list(config.model.channels)
    weight0, weight1, layouts = build_weight_dprams(
        layer_data, image_sizes, input_channels, output_channels
    )
    fc_weights, fc_biases = _make_fc_data(model, output_scales[-1])
    fc_q = np.frombuffer(fc_weights, dtype=np.int8).reshape(10, 64)
    fc_bias_q = np.frombuffer(fc_biases, dtype="<i4")
    final_map, layer_outputs = run_integer_cnn(
        sample_rgb, layer_data, return_intermediates=True
    )
    summed_maps = final_map.reshape(64, 4).sum(axis=1).astype(np.int64)
    scores = np.einsum("c,kc->k", summed_maps, fc_q.astype(np.int64))
    scores += fc_bias_q.astype(np.int64)
    predicted_class = int(np.argmax(scores))

    normalized_sample = torch.from_numpy(
        (
            (
                sample_rgb.astype(np.float32) / 255.0
                - np.asarray(RGB_MEAN, dtype=np.float32)[None, None, :]
            )
            / np.asarray(RGB_STD, dtype=np.float32)[None, None, :]
        ).transpose(2, 0, 1)[None]
    ).to(device)
    with torch.no_grad():
        float_logits = model(normalized_sample)
    float_class = int(float_logits.argmax(dim=1).item())

    output_dir.mkdir(parents=True, exist_ok=True)

    # Golden-reference data for layer-by-layer software/hardware verification.
    # sample_rgb.npy is the exact HWC RGB uint8 image used for these outputs.
    np.save(output_dir / "sample_rgb.npy", sample_rgb)
    layer_output_metadata: list[dict[str, Any]] = []
    for layer_index, layer_output in enumerate(layer_outputs, start=1):
        npy_path = output_dir / f"layer{layer_index}_golden.npy"
        bin_path = output_dir / f"layer{layer_index}_golden.bin"
        np.save(npy_path, layer_output)
        # Raw channel-first uint8 bytes; useful later once the hardware dump
        # has been converted to the same [C, H, W] byte order.
        bin_path.write_bytes(layer_output.tobytes(order="C"))
        layer_output_metadata.append(
            {
                "layer": layer_index,
                "shape_chw": list(layer_output.shape),
                "dtype": str(layer_output.dtype),
                "npy_file": npy_path.name,
                "raw_bin_file": bin_path.name,
                "min": int(layer_output.min()),
                "max": int(layer_output.max()),
            }
        )
        print(f"Saved layer {layer_index} golden output: {npy_path}")

    np.save(output_dir / "gap_golden.npy", summed_maps)
    np.save(output_dir / "fc_scores_golden.npy", scores)
    bank_bytes = b"".join(struct.pack("<I", word) for word in weight0 + weight1)
    image_bytes = b"".join(
        struct.pack("<I", word)
        for image in test_images
        for word in _pack_rgb_image(image)
    )
    expected_labels_bytes = b"".join(
        struct.pack("<I", label) for label in test_labels
    )
    bundle = (
        bank_bytes
        + image_bytes
        + fc_weights
        + fc_biases
        + expected_labels_bytes
    )
    bundle_path = output_dir / "cnn_model_bundle.bin"
    bundle_path.write_bytes(bundle)
    metadata = {
        "format": "CNN_CONV v2",
        "rgb": True,
        "blob_layout": layouts,
        "blob_word_addresses": [entry["blob_word"] for entry in layouts],
        "header_byte_addresses": [
            entry["header_byte_address"] for entry in layouts
        ],
        "weight0_words": len(weight0),
        "weight1_words": len(weight1),
        "weight0_flash_offset": FLASH_WEIGHT0_OFFSET,
        "weight1_flash_offset": FLASH_WEIGHT1_OFFSET,
        "test_image_flash_offset": FLASH_TEST_IMAGE_OFFSET,
        "test_image_count": TEST_IMAGE_COUNT,
        "test_images_per_class": TEST_IMAGES_PER_CLASS,
        "test_image_indices": test_indices,
        "test_image_bytes": TEST_IMAGE_BYTES,
        "test_image_words": TEST_IMAGE_WORDS,
        "fc_flash_offset": FLASH_FC_OFFSET,
        "fc_weight_bytes": len(fc_weights),
        "fc_bias_bytes": len(fc_biases),
        "expected_labels_flash_offset": FLASH_EXPECTED_LABELS_OFFSET,
        "test_labels": test_labels,
        "test_label": sample_label,
        "integer_prediction": predicted_class,
        "fake_quant_model_prediction": float_class,
        "integer_matches_fake_quant_model": predicted_class == float_class,
        "integer_scores": scores.tolist(),
        "output_scales": output_scales,
        "layer_output_reference": layer_output_metadata,
        "bundle_bytes": len(bundle),
        "bundle_path": str(bundle_path),
    }
    (output_dir / "cnn_model_bundle.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"Bundle: {bundle_path} ({len(bundle)} bytes)")
    print(
        f"Layer header bytes: "
        + ", ".join(str(entry["header_byte_address"]) for entry in layouts)
    )
    print(
        f"Test set: {TEST_IMAGE_COUNT} balanced images; sample 0 "
        f"integer prediction={predicted_class}, fake-quant prediction={float_class}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/INT4/golden_model_qat_INT4.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/INT4"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--calibration-count", type=int, default=512)
    args = parser.parse_args()
    export_bundle(
        args.checkpoint,
        args.output_dir,
        args.data_root,
        args.calibration_count,
    )


if __name__ == "__main__":
    main()
