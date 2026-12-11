from pathlib import Path

# Dossier racine du projet (src/nf1/config.py -> on remonte de 2 dossiers)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Chemins
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "dataset-uci.xlsx"
DATA_CLEAN = PROJECT_ROOT / "data" / "processed" / "nf1_clean.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"

# Réglages
SEED = 42
TEST_SIZE = 0.2

# Colonnes
TARGET = "Case Type"
INDEX_COLUMN = "Unnamed: 0"
AGE_COLUMNS = ["Age of Mother", "Age of Father", "Age at First Diagnosis"]
BINARY_COLUMNS = [
    "Tumour Case",
    "Café au lait (CLS)",
    "Axillary Freckles",
    "Inguinal Freckles",
    "Lisch Nodules",
    "Dermal Neurofibromins",
    "Plexiform Neurofibromins",
    "Optic Glioma",
    "Skeletal Dysplasia",
    "Learning Disability",
    "Hypertension",
    "Astrocytoma",
    "Hamartoma",
    "Scoliosis",
    "Other Symptoms",
]
FEATURES = AGE_COLUMNS + BINARY_COLUMNS
