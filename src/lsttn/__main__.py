"""Phase F: vanilla LSTTN forecasting (pretraining stage skipped -- reuses an
existing pretrained STRL checkpoint at src/lsttn/pretrained/strl_pems04.pt).

Run with: uv run python -m src.lsttn
Debug-only override: uv run python -m src.lsttn --max-epochs 2
"""

import argparse

from ..preprocessor.protocol import REPO_ROOT, load_protocol
from . import forecast

PROCESSED_DIR = REPO_ROOT / "dataset" / "processed" / "PEMS04_protocol"
PREDICTIONS_DIR = REPO_ROOT / "predictions"
SAVED_MODELS_DIR = REPO_ROOT / "results" / "lsttn_saved_models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-epochs", type=int, default=None,
                         help="Debug-only override of the published max_epoch (100).")
    args = parser.parse_args()
    if args.max_epochs is not None:
        print(f"[DEBUG OVERRIDE] max_epochs={args.max_epochs} -- for plumbing verification only, "
              f"NOT the reported run.")

    protocol = load_protocol()
    ds_cfg = protocol["dataset"]
    seed = protocol["reproducibility"]["seed"]

    forecast.run(
        PROCESSED_DIR, PREDICTIONS_DIR, SAVED_MODELS_DIR,
        channel_used=ds_cfg["channel_used"], steps_per_day=ds_cfg["steps_per_day"], seed=seed,
        max_epochs=args.max_epochs,
    )


if __name__ == "__main__":
    main()
