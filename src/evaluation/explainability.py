import logging

import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)

def create_shap(pipeline, X_train, X_test) -> dict:
    logger.info("Creating SHAP plots...")
    model = pipeline.named_steps["model"]

    X_train_fe = pipeline.named_steps["features"].transform(X_train)
    X_train_processed = pipeline.named_steps["preprocessor"].transform(X_train_fe)

    X_test_fe = pipeline.named_steps["features"].transform(X_test)
    X_test_processed = pipeline.named_steps["preprocessor"].transform(X_test_fe)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    X_processed = pd.DataFrame(X_test_processed, columns=feature_names)

    if isinstance(model, (RandomForestClassifier, XGBClassifier, LGBMClassifier, CatBoostClassifier)):
        explainer = shap.TreeExplainer(model)
    elif isinstance(model, LogisticRegression):
        X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
        background = shap.sample(X_train_df, 100)
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.Explainer(model)

    shap_values = explainer(X_processed)

    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    fig_summary, ax = plt.subplots()
    shap.plots.beeswarm(shap_values, ax=ax, show=False, plot_size=None)
    fig_summary.suptitle("Summary Plot")
    fig_summary.tight_layout()

    fig_bar, ax = plt.subplots()
    shap.plots.bar(shap_values, ax=ax, show=False)
    fig_bar.suptitle("Bar Plot")
    fig_bar.tight_layout()

    shap.plots.waterfall(shap_values[0], show=False)
    fig_waterfall = plt.gcf()
    fig_waterfall.axes[0].set_title("Waterfall Plot")
    fig_waterfall.tight_layout()

    return {
        "Summary Plot": fig_summary,
        "Bar Plot": fig_bar,
        "Waterfall Plot": fig_waterfall,
    }


def create_feature_importance(pipeline) -> pd.DataFrame:
    logger.info("Creating feature importance...")
    model = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_).ravel()
    else:
        raise AttributeError(f"{type(model).__name__} has no feature_importances_ / coef_")

    df = pd.DataFrame({"feature": feature_names, "importance": values})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    logger.info("Top 10 features:\n%s", df.head(10).to_string())
    return df