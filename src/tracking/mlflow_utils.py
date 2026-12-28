import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import REGISTERED_MODEL_NAME


def setup_mlflow(experiment_name: str) -> None:
    mlflow.set_experiment(experiment_name)


def log_param(best_name: str, cv, n_trials: int, best_params: dict) -> None:
    mlflow.log_param("best_model", best_name)
    mlflow.log_param("cv_folds", cv.get_n_splits())
    mlflow.log_param("optuna_trials", n_trials)
    mlflow.log_params(best_params)


def log_metrics(metrics: dict) -> None:
    for key in [
        "train_accuracy", "train_f1", "train_roc_auc",
        "oof_train_accuracy", "oof_train_f1", "oof_train_roc_auc",
        "test_accuracy", "test_f1", "test_roc_auc",
        "best_threshold",
    ]:
        mlflow.log_metric(key, metrics[key])

    mlflow.log_text(metrics["train_classification_report"], "train_classification_report.txt")
    mlflow.log_text(metrics["test_classification_report"], "test_classification_report.txt")
    mlflow.log_text(str(metrics["train_confusion_matrix"]), "train_confusion_matrix.txt")
    mlflow.log_text(str(metrics["test_confusion_matrix"]), "test_confusion_matrix.txt")


def log_artifacts(importance: pd.DataFrame, shap_figures: dict) -> None:
    mlflow.log_text(importance.to_csv(index=False), "feature_importance.csv")
    mlflow.log_figure(shap_figures["Summary Plot"], "shap_summary.png")
    mlflow.log_figure(shap_figures["Bar Plot"], "shap_bar.png")
    mlflow.log_figure(shap_figures["Waterfall Plot"], "shap_waterfall.png")


def log_model(pipeline) -> None:
    model_info = mlflow.sklearn.log_model(
        pipeline,
        name="model",
        serialization_format="cloudpickle",
        pip_requirements=None,
        registered_model_name=REGISTERED_MODEL_NAME,
    )
    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="production",
        version=model_info.registered_model_version
    )