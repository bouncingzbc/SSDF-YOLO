#!/usr/bin/env python3
"""Train SSDF-YOLO (G3: Gated-SPD + SSDF with both prompts) on a custom dataset.

Run from the repository root:

    python scripts/train.py --data /path/to/dataset/data.yaml

Check the model structure and gradient flow without starting training:

    python scripts/train.py --check-only

Pass the data.yaml file for any compatible detection dataset with --data.
The dataset itself is not included in this repository. The default model YAML is:
    configs/models/G3_GatedSPD_SSDF_both.yaml
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path


# Repository layout:
# SSDF-YOLO/
# ├── ultralytics/
# ├── configs/
# │   └── models/GatedSPD_SSDF_both.yaml
# └── scripts/train.py
REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = REPO_ROOT / "ultralytics"
DEFAULT_MODEL = REPO_ROOT / "configs" / "models" / "GatedSPD_SSDF_both.yaml"
DEFAULT_PROJECT = REPO_ROOT / "runs" / "train"

# Preserve the experimental training setup used for the mainline run.
DEFAULT_EPOCHS = 500
DEFAULT_IMAGE_SIZE = 640
DEFAULT_BATCH_SIZE = 32
DEFAULT_WORKERS = 4
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_GATE_LAM = 0.5
DEFAULT_GATE_TAU = 1.0


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a path relative to the repository root unless it is absolute."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def collect_tensors(value):
    """Collect tensors recursively from nested model outputs."""
    import torch

    if torch.is_tensor(value):
        return [value]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in collect_tensors(item)]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in collect_tensors(item)]
    return []


def verify_final_ssdf_implementation(ssdf_class) -> None:
    """Reject an outdated SSDF implementation that predates the final scale prompt."""
    source = "".join(inspect.getsource(ssdf_class.forward).split())
    expected = "torch.tanh(self.scale_prompt)*(detail-semantic)"
    if expected not in source:
        raise RuntimeError(
            "The loaded SSDF.forward() does not match the final implementation. "
            "Expected: scale = torch.tanh(self.scale_prompt) * (detail - semantic). "
            "Check ultralytics/nn/modules/block.py before training."
        )


def build_and_check_model(model_yaml: Path, lam: float, tau: float):
    """Build G3 and verify its modules, gate kernels, and gradient flow."""
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn import tasks
    from ultralytics.nn.modules.block import GatedSPDConv, RSAPrompt, SPDConv, SSDF

    # Make sure the repository's customized source is used, not a pip installation.
    loaded_package = Path(ultralytics.__file__).resolve()
    expected_package = LOCAL_ULTRALYTICS.resolve()
    if loaded_package.parent != expected_package:
        raise RuntimeError(
            "The wrong Ultralytics package was imported.\n"
            f"Loaded:   {loaded_package}\n"
            f"Expected: {expected_package}\n"
            "Run this script from the SSDF-YOLO repository and keep the customized "
            "ultralytics/ directory at the repository root."
        )

    # tasks.py must register the custom classes directly. Do not monkey-patch
    # SPDConv to point to GatedSPDConv at runtime.
    if getattr(tasks, "SPDConv", None) is not SPDConv:
        raise RuntimeError("tasks.py does not register the original SPDConv class correctly.")
    if getattr(tasks, "GatedSPDConv", None) is not GatedSPDConv:
        raise RuntimeError("tasks.py does not register GatedSPDConv correctly.")
    if getattr(tasks, "SSDF", None) is not SSDF:
        raise RuntimeError("tasks.py does not register SSDF correctly.")
    if tasks.SPDConv is tasks.GatedSPDConv:
        raise RuntimeError("SPDConv and GatedSPDConv must remain separately registered classes.")

    if not 0.0 <= lam <= 1.0:
        raise ValueError("--lam must be between 0 and 1.")
    if tau <= 0.0:
        raise ValueError("--tau must be greater than 0.")

    # Set the defaults before parsing the model YAML so all four gate modules
    # are initialized with the same values.
    GatedSPDConv.DEFAULT_LAM = lam
    GatedSPDConv.DEFAULT_TAU = tau

    if not model_yaml.is_file():
        raise FileNotFoundError(
            f"Model YAML not found: {model_yaml}\n"
            "Place G3_GatedSPD_SSDF_both.yaml in configs/models/, "
            "or pass its location with --model."
        )

    verify_final_ssdf_implementation(SSDF)
    model = YOLO(str(model_yaml))
    modules = list(model.model.modules())

    gates = [module for module in modules if isinstance(module, GatedSPDConv)]
    plain_spd = [module for module in modules if type(module) is SPDConv]
    ssdf_modules = [module for module in modules if isinstance(module, SSDF)]
    rsa_modules = [module for module in modules if isinstance(module, RSAPrompt)]

    if len(gates) != 4:
        raise RuntimeError(f"G3 must contain exactly 4 GatedSPDConv modules; found {len(gates)}.")
    if plain_spd:
        raise RuntimeError(
            f"G3 unexpectedly contains {len(plain_spd)} plain SPDConv modules."
        )
    if len(ssdf_modules) != 1 or ssdf_modules[0].prompt_mode != "both":
        modes = [getattr(module, "prompt_mode", None) for module in ssdf_modules]
        raise RuntimeError(
            "G3 must contain exactly one SSDF module with prompt_mode='both'; "
            f"found {len(ssdf_modules)} module(s), modes={modes}."
        )
    if rsa_modules:
        raise RuntimeError("G3 must not contain RSA/RSAPrompt modules.")

    # The final Gated-SPD implementation uses a 3x3 spatial gate convolution.
    for index, gate in enumerate(gates, start=1):
        gate_conv = getattr(gate, "gate_conv", None)
        if not isinstance(gate_conv, torch.nn.Conv2d):
            raise RuntimeError(f"GatedSPDConv #{index} has no valid gate_conv.")
        if gate_conv.kernel_size != (3, 3):
            raise RuntimeError(
                f"GatedSPDConv #{index} uses gate kernel {gate_conv.kernel_size}; expected (3, 3)."
            )
        if gate_conv.stride != (1, 1) or gate_conv.padding != (1, 1):
            raise RuntimeError(
                f"GatedSPDConv #{index} must use stride=1 and padding=1 in its 3x3 gate."
            )

    print(
        "[MODEL VERIFIED] "
        f"GatedSPDConv={len(gates)} (3x3 gates), "
        "SSDF=1 (both prompts), plain SPDConv=0, RSA=absent",
        flush=True,
    )
    print(f"[GATE SETTINGS] lambda={lam}, tau={tau}", flush=True)

    # Run a small CPU forward/backward check before a long training job.
    # Evaluation mode prevents this check from updating BatchNorm running stats.
    network = model.model
    was_training = network.training
    network.eval()
    network.zero_grad(set_to_none=True)
    try:
        sample = torch.randn(1, 3, 128, 128)
        outputs = network(sample)
        output_tensors = collect_tensors(outputs)
        if not output_tensors:
            raise RuntimeError("The model forward pass did not produce any tensors.")

        test_loss = sum(tensor.float().mean() for tensor in output_tensors)
        test_loss.backward()

        if lam > 0.0:
            missing_gradients = [
                index
                for index, gate in enumerate(gates, start=1)
                if gate.gate_conv.weight.grad is None
            ]
            if missing_gradients:
                raise RuntimeError(
                    "Gradient flow is missing from GatedSPDConv gate(s): "
                    f"{missing_gradients}."
                )

        print("[PREFLIGHT PASSED] Model construction, forward pass, and backward pass.", flush=True)
    finally:
        network.zero_grad(set_to_none=True)
        network.train(was_training)

    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the final SSDF-YOLO G3 model on a custom detection dataset."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the dataset data.yaml (required for training; not needed for --check-only).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
        help="Path to the G3 model YAML.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", type=str, default="0", help="GPU index, such as 0, or 'cpu'.")
    parser.add_argument("--lam", type=float, default=DEFAULT_GATE_LAM)
    parser.add_argument("--tau", type=float, default=DEFAULT_GATE_TAU)
    parser.add_argument(
        "--project",
        type=str,
        default=str(DEFAULT_PROJECT),
        help="Directory in which training runs are saved.",
    )
    parser.add_argument("--name", type=str, default="SSDF-YOLO-G3")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Build the model and test forward/backward without training.",
    )
    return parser.parse_args()


def main():
    # Ensure local source takes precedence over any installed Ultralytics package.
    sys.path.insert(0, str(REPO_ROOT))

    args = parse_args()
    if not args.check_only and not args.data:
        raise SystemExit("Error: --data is required for training. See --help for usage.")

    model_yaml = resolve_repo_path(args.model)
    model = build_and_check_model(model_yaml, args.lam, args.tau)

    if args.check_only:
        print("[CHECK ONLY] No training was started.")
        return

    data_yaml = resolve_repo_path(args.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset data YAML not found: {data_yaml}")

    project_dir = resolve_repo_path(args.project)
    output_dir = project_dir / args.name
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "To avoid overwriting or silently creating a numbered run, choose a new --name "
            "or move the existing output directory."
        )

    print(f"[DATA] {data_yaml}", flush=True)
    print(f"[OUTPUT] {output_dir}", flush=True)
    print(
        f"[TRAINING] epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
        f"workers={args.workers}, optimizer=SGD, lr0={DEFAULT_LEARNING_RATE}, "
        f"pretrained=False, device={args.device}",
        flush=True,
    )

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        optimizer="SGD",
        lr0=DEFAULT_LEARNING_RATE,
        pretrained=False,
        project=str(project_dir),
        name=args.name,
        exist_ok=False,
    )

    print("[SUCCESS] SSDF-YOLO training finished.", flush=True)


if __name__ == "__main__":
    main()
