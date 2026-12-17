from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_JM1 = BASE_DIR / "data" / "raw" / "jm1.arff"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "clean.csv"
SPLIT_INDEX_CSV = PROCESSED_DIR / "split_index.csv"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_CSV = RESULTS_DIR / "metrics.csv"
ROC_JSON = RESULTS_DIR / "roc_data.json"

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5
LABEL_COL = "defects"