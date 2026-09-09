import argparse
import logging
import os
import warnings
from types import SimpleNamespace

import torch

from data_loader import get_cifar10_loaders
from model import QuantModel
from test import test
from train import train
from utils.config import load_config

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")


def extract_brevitas_scales(model):
    """Extract scale tensors directly from Brevitas quant layers."""
    scales = {}
    for name, module in model.named_modules():
        if hasattr(module, "quant_weight") and callable(module.quant_weight):
            qw = module.quant_weight()
            if qw is not None and hasattr(qw, "scale"):
                scales[f"{name}.weight"] = qw.scale.detach().cpu().flatten().tolist()
        if hasattr(module, "quant_act") and callable(module.quant_act):
            qa = module.quant_act()
            if qa is not None and hasattr(qa, "scale"):
                scales[f"{name}.act"] = qa.scale.detach().cpu().flatten().tolist()
    return scales


def save_experiment_artifacts(net, quant_bits_name: str):
    """Save model checkpoints and scale artifacts for Brevitas model."""
    print("\n--- Saving Experiment Artifacts ---")
    os.makedirs(f"models/{quant_bits_name}", exist_ok=True)

    # 1. Save standard PyTorch/Brevitas QAT Checkpoint
    qat_path = f"models/{quant_bits_name}/quant_model_qat_{quant_bits_name}.pt"
    torch.save(net.state_dict(), qat_path)
    print(f" -> Saved QAT Checkpoint:          {qat_path}")

    # 2. Extract and Save Scales Profile directly from Brevitas layers
    scales = extract_brevitas_scales(net)
    scales_path = f"models/{quant_bits_name}/scales_{quant_bits_name}.pt"
    torch.save(scales, scales_path)
    print(f" -> Saved Scales Profile:         {scales_path}")


def main(force_train: bool = False, quant_bits_name: str = "INT4"):
    config: SimpleNamespace = load_config()  # type: ignore
    train_config = config.train

    MODEL_PATH = f"./models/{quant_bits_name}/quant_model_qat_{quant_bits_name}.pt"

    print(f"Pipeline Setup: [Mode: Brevitas QAT] [Target Precision: {quant_bits_name}]")

    # Change device selection to avoid MPS with Brevitas
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    classes = (
        "plane",
        "car",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    )

    trainloader, valloader, testloader = get_cifar10_loaders(
        root=config.data.root,
        batch_size=train_config.batch_size,
        greyscale=getattr(config.model, "greyscale", False),
        num_workers=train_config.num_workers,
        val_split=train_config.val_split,
    )

    # 1. Instantiate Brevitas QuantModel
    net = QuantModel()

    # 2. Checkpoint Loading / Training
    if os.path.exists(MODEL_PATH) and not force_train:
        print(f"\nFound checkpoint: {MODEL_PATH} — loading...")
        net.load_state_dict(
            torch.load(MODEL_PATH, map_location=device, weights_only=True)
        )
        print("Loaded.")
    else:
        print("\nNo checkpoint found — training from scratch...")
        train(trainloader, valloader, net, device)
        print("Training complete.")
        best_ckpt = "./models/best_checkpoint.pt"
        if os.path.exists(best_ckpt):
            print("Loading best checkpoint from training...")
            net.load_state_dict(
                torch.load(best_ckpt, map_location=device, weights_only=True)
            )

    net.to(device)

    # 3. Evaluate Model Accuracy
    print("\n--- Accuracy Evaluation ---")
    acc = test(testloader, classes, net, device, quantized=True)
    print(f"\nModel Accuracy: {acc:.2f}%")

    # 4. Save Experiment Artifacts
    save_experiment_artifacts(net, quant_bits_name)
    print("\nPipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train, evaluate, and export Brevitas QuantModel.")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train from scratch even if a checkpoint exists.",
    )
    parser.add_argument(
        "--quant-bits",
        default="INT4",
        help="Target weight precision label (default: INT4).",
    )
    args = parser.parse_args()
    main(force_train=args.train, quant_bits_name=args.quant_bits)
