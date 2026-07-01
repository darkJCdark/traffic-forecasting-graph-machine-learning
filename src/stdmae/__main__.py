"""Phase E (part 2): STD-MAE, a two-stage model (masked pretrain -> forecast).

Run with:
  uv run python -m src.stdmae pretrain smae
  uv run python -m src.stdmae pretrain tmae
  uv run python -m src.stdmae forecast

Debug-only overrides: `--max-epochs N` on any subcommand.

See src/stdmae/pretrain.py and src/stdmae/forecast.py for the stage
implementations, src/stdmae/bridge.py for the data bridge, and
src/stdmae/env_shim.py for the (non-invasive) compatibility shims needed to
import STD-MAE's bundled code under our torch 2.12/numpy 2.4 environment.
"""

import argparse
from pathlib import Path

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from . import forecast, pretrain

PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
CHECKPOINTS_DIR = REPO_ROOT / "results" / "stdmae_checkpoints"
PREDICTIONS_DIR = REPO_ROOT / "predictions"
SAVED_MODELS_DIR = REPO_ROOT / "results" / "stdmae_saved_models"


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)

    p_pre = sub.add_parser("pretrain")
    p_pre.add_argument("variant", choices=["smae", "tmae"])
    p_pre.add_argument("--max-epochs", type=int, default=None)
    p_pre.add_argument("--batch-size", type=int, default=None)

    p_fc = sub.add_parser("forecast")
    p_fc.add_argument("--max-epochs", type=int, default=None)
    p_fc.add_argument("--tmae-ckpt", type=str, default=None,
                       help="Override path to TMAE checkpoint (default: our own pretrained one).")
    p_fc.add_argument("--smae-ckpt", type=str, default=None,
                       help="Override path to SMAE checkpoint (default: our own pretrained one).")

    args = parser.parse_args()
    protocol = load_protocol()
    ds_cfg = protocol["dataset"]
    seed = protocol["reproducibility"]["seed"]

    if args.stage == "pretrain":
        if args.max_epochs is not None or args.batch_size is not None:
            print(f"[DEBUG OVERRIDE] max_epochs={args.max_epochs}, batch_size={args.batch_size} "
                  f"-- for plumbing verification only, NOT the reported run.")
        ckpt_path = CHECKPOINTS_DIR / f"{args.variant.upper()}_PEMS04_ours.pt"
        pretrain.run(
            args.variant, PROCESSED_DIR, ckpt_path, channel_used=ds_cfg["channel_used"], seed=seed,
            max_epochs=args.max_epochs, batch_size=args.batch_size,
        )
    elif args.stage == "forecast":
        if args.max_epochs is not None:
            print(f"[DEBUG OVERRIDE] max_epochs={args.max_epochs} "
                  f"-- for plumbing verification only, NOT the reported run.")
        tmae_ckpt = CHECKPOINTS_DIR / "TMAE_PEMS04_ours.pt" if args.tmae_ckpt is None else Path(args.tmae_ckpt)
        smae_ckpt = CHECKPOINTS_DIR / "SMAE_PEMS04_ours.pt" if args.smae_ckpt is None else Path(args.smae_ckpt)
        forecast.run(
            PROCESSED_DIR, tmae_ckpt, smae_ckpt, PREDICTIONS_DIR, SAVED_MODELS_DIR,
            channel_used=ds_cfg["channel_used"], steps_per_day=ds_cfg["steps_per_day"], seed=seed,
            max_epochs=args.max_epochs,
        )


if __name__ == "__main__":
    main()
