"""Final enriched (81-feature) runs: tuned GPU regression v12 + classification.
Both use DRUG_FEATURE_PROFILE=enriched (set before importing src.config)."""
import os, sys, warnings
os.environ["DRUG_FEATURE_PROFILE"] = "enriched"
sys.path.insert(0, "/home/jovyan/bare-gpu/ST01_TIGER/cruk-hackathon-ai-and-cancer-omics/gene_level_actionability_scoring_final")
warnings.filterwarnings("ignore")
from src.regression.train import train
from src.classification import classify
from src.utils import close_log

print("########## ENRICHED REGRESSION v12 (XGBoostGPU, tuned, full) ##########", flush=True)
try:
    train(version=12, model_name="XGBoostGPU", full=True)
finally:
    close_log()

print("########## ENRICHED CLASSIFICATION (tuned) ##########", flush=True)
try:
    classify.run()
finally:
    close_log()

print("########## ENRICHED RUNS COMPLETE ##########", flush=True)
