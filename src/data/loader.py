import pandas as pd

from src.config import DATA_PATH

def load_path(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)
