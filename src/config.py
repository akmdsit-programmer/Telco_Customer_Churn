from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_TRIALS = 20

EXPERIMENT_NAME = "Telco_Customer_Churn"
REGISTERED_MODEL_NAME = "Telco_Customer_Churn"

TARGET_COL = "Churn"

DROP_COLS = ["customerID"]