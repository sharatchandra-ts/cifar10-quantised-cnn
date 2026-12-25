# RGB CIFAR-10 CNN and coprocessor export

The model is configured for RGB CIFAR-10 input (`model.greyscale: false`) and four convolution blocks with channels `[16, 32, 64, 64]`, max-pooling, batch normalization, ReLU, global average pooling, and a 10-class linear head. Inputs are scaled to `[0, 1]` without mean-centering so the hardware's zero padding matches training; `negative_slope` must remain zero because CNN_CONV supports ReLU.

## Reproduce the firmware model bundle

Run these commands from the repository root. `main.py` trains the INT4 QAT model
and saves `models/best_checkpoint.pt` (as well as the QAT checkpoint and
evaluation artifacts). The exporter uses the best training checkpoint to create
the coprocessor bundle:

```bash
uv run python main.py
uv run python -m scripts.export_coprocessor \
  --checkpoint models/best_checkpoint.pt \
  --data-root data \
  --output-dir models/INT4
```

If you already have the desired checkpoint, run only the exporter command.

Both training and export download CIFAR-10 into `data/` if it is missing. Export
uses the test split: 512 evenly spaced test images calibrate activation scales,
and 100 images per class are selected in interleaved class order for firmware
testing. It folds input normalization and BatchNorm into the convolution
parameters, quantizes and packs the weights, and writes
`models/INT4/cnn_model_bundle.bin` plus `cnn_model_bundle.json`. The binary
contains two 4096-word weight-DPRAM banks, CNN_CONV headers, the 1000 planar RGB
test images and labels, and quantized classifier parameters.

To use the result with the firmware, copy `models/INT4/cnn_model_bundle.bin`
to `cnn-firmware/firmware/data/cnn_model_bundle.bin`, then build the firmware
flash image. The JSON metadata and binary should always be regenerated together.
To reproduce the exact bundle, use the same QAT checkpoint, CIFAR-10 data,
configuration, and Python/PyTorch environment; retraining from scratch is not
guaranteed to produce bit-identical weights.

The exporter follows the `CNN_CONV` instruction header and the DPRAM/INT4 layout described in the supplied hardware specification and dataflow document. The firmware runs GAP and the small classifier from XIP flash. The hardware result still requires running the built firmware on the CNN-enabled SoC/FPGA.
