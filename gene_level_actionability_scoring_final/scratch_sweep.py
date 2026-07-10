"""Driver: complete the model sweep with fully-populated outputs.

Trains each remaining candidate to a fixed version (so v2..v11 == the 10
non-baseline candidates in candidate order), each with full downstream
artifacts (evaluate -> score -> visualize). v1 is the legacy 6-feature
baseline and is left untouched; v2/v3 (Ridge/ElasticNet) already have their
training artifacts and are backfilled separately.
"""
import sys
import warnings
warnings.filterwarnings("ignore")

from src.regression.train import train
from src.utils import close_log

PLAN = [
    (4, "RandomForest"),
    (5, "ExtraTrees"),
    (6, "HistGBM"),
    (7, "LightGBM"),
    (8, "XGBoost"),
    (9, "CatBoost"),
    (10, "MLP"),
    (11, "StackingEnsemble"),
]

for version, name in PLAN:
    print(f"\n########## v{version}: {name} ##########", flush=True)
    try:
        train(version=version, model_name=name, full=True)
    except Exception as exc:
        print(f"!!! v{version} {name} FAILED: {exc}", file=sys.stderr, flush=True)
        import traceback; traceback.print_exc()
    finally:
        close_log()

print("\n########## SWEEP COMPLETE ##########", flush=True)
