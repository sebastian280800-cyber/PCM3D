#!/usr/bin/env python3
"""
Reconstruct a minimal nnU-Net v2 trained-model folder from the public
Xuvessel checkpoint. Standard nnU-Net checkpoints store their plans and
dataset JSON in init_args; this script verifies that assumption before writing.
"""
from pathlib import Path
import argparse
import json
import shutil
import torch


def find_value(d, names):
    if not isinstance(d, dict):
        return None
    for n in names:
        if n in d:
            return d[n]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-model-folder", required=True)
    ap.add_argument("--repo-dataset-json", required=False)
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    out = Path(args.out_model_folder).expanduser().resolve()
    fold = out / "fold_0"
    fold.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    print("Checkpoint top-level keys:", sorted(map(str, ckpt.keys())) if isinstance(ckpt, dict) else type(ckpt))
    if not isinstance(ckpt, dict):
        raise RuntimeError("Checkpoint is not a dict; cannot reconstruct nnU-Net model folder.")

    init_args = ckpt.get("init_args", {})
    print("init_args keys:", sorted(map(str, init_args.keys())) if isinstance(init_args, dict) else type(init_args))

    plans = find_value(init_args, ["plans"])
    dataset_json = find_value(init_args, ["dataset_json"])
    configuration = find_value(init_args, ["configuration", "configuration_name"])
    trainer_name = ckpt.get("trainer_name", "nnUNetTrainer")

    if plans is None:
        raise RuntimeError(
            "Checkpoint does not contain init_args['plans']. "
            "The public repository also does not ship plans.json, so automated inference cannot proceed safely."
        )
    if dataset_json is None and args.repo_dataset_json:
        dataset_json = json.loads(Path(args.repo_dataset_json).read_text())
    if dataset_json is None:
        raise RuntimeError("No dataset_json found in checkpoint or supplied from repository.")

    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    (out / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    shutil.copy2(ckpt_path, fold / "checkpoint_best.pth")

    meta = {
        "trainer_name": trainer_name,
        "configuration": configuration,
        "checkpoint_source": str(ckpt_path),
        "labels": dataset_json.get("labels", {}),
        "channel_names": dataset_json.get("channel_names", {}),
    }
    (out / "PCM_XUVESSEL_MODEL_REBUILD_METADATA.json").write_text(json.dumps(meta, indent=2))

    print("MODEL FOLDER REBUILD PASS")
    print("Trainer:", trainer_name)
    print("Configuration:", configuration)
    print("Labels:", dataset_json.get("labels", {}))
    print("Model folder:", out)


if __name__ == "__main__":
    main()
