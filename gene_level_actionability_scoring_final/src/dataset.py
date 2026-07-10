"""Build the merged, model-ready training dataset.

The training universe is **every gene that carries a TCRD TDL label** (the
ground-truth actionability tier). Each gene is joined to its agreed real
features. The result is written to a single transparent CSV so the exact table
the model trains on can be inspected and versioned.
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import config, sources
from .features import build_feature_frame
from .utils import log, ensure_parent, start_log, close_log


def build_dataset() -> pd.DataFrame:
    """Return the merged frame: gene, tdl_raw, tdl_label, + NUMERIC_FEATURES."""
    labels = sources.load_tdl_labels()
    log(f"Training universe: {len(labels):,} TDL-labelled genes")

    df = build_feature_frame(labels[["gene", "tdl_raw", config.LABEL_COLUMN]])

    # Column order: identifiers/label first, then features.
    front = ["gene", "tdl_raw", config.LABEL_COLUMN]
    df = df[front + config.NUMERIC_FEATURES]

    log("Label distribution: "
        + ", ".join(f"{config.LABEL_TO_TDL[k]}({k})={v}"
                    for k, v in df[config.LABEL_COLUMN].value_counts().sort_index().items()))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged training dataset from real data")
    parser.add_argument("--output", default=str(config.OUTPUT_ROOT / "merged_training_data.csv"))
    args = parser.parse_args()

    start_log("dataset")
    try:
        df = build_dataset()
        ensure_parent(args.output)
        df.to_csv(args.output, index=False)
        log(f"Saved merged training dataset: {args.output}  (rows={len(df)}, cols={df.shape[1]})")
        print(f"Saved merged training dataset: {args.output}")
    finally:
        close_log()


if __name__ == "__main__":
    main()
