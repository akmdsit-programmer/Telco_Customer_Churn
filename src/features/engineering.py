import numpy as np
import pandas as pd

from src.config import DROP_AFTER_FE

import numpy as np
import pandas as pd


def create_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df["charges_per_month"] = (
        df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    )

    df["tenure_years"] = df["tenure"] / 12

    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["is_loyal"] = (df["tenure"] >= 48).astype(int)

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 100],
        labels=["0-1y", "1-2y", "2-4y", "4+y"],
    ).astype(str)

    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]
    df["num_services"] = sum(
        (df[col] == "Yes").astype(int) for col in service_cols
    )

    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["is_two_year"] = (df["Contract"] == "Two year").astype(int)

    df["has_internet"] = (df["InternetService"] != "No").astype(int)
    df["is_fiber"] = (df["InternetService"] == "Fiber optic").astype(int)

    df["price_change_ratio"] = (
        df["MonthlyCharges"] / df["charges_per_month"]
    )

    return df