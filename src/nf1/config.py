from pathlib import Path

# Dossier racine du projet (src/nf1/config.py -> on remonte de 2 dossiers)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "dataset-uci.xlsx"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
TEST_SIZE = 0.2

cols_age = ["Age of Mother", "Age of Father", "Age at First Diagnosis"]