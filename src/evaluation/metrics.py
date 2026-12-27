import logging

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

logger = logging.getLogger(__name__)

def get_oof_probs(pipeline, X_train, y_train, cv: StratifiedKFold) -> np.ndarray:
    logger.info("Getting OOF predictions...")
    probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    return probs

def find_best_threshold(
        y_true: pd.Series, oof_probs: np.ndarray, thresholds: np.ndarray | None = None
) -> float:
    logger.info("Start finding best thresholds...")
    if thresholds is None:
        thresholds = np.arange(0, 1, 0.01)

    best_f1 = -1
    best_threshold = 0
    for threshold in thresholds:
        prediction = (oof_probs > threshold).astype(int)
        f1 = f1_score(y_true, prediction)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    logger.info("Finished finding best thresholds.")
    return best_threshold


def evaluate_model(
        pipeline: Pipeline,
        X_train: pd.DataFrame, y_train: pd.Series,
        X_test: pd.DataFrame,  y_test: pd.Series, oof_probs: np.ndarray,
) -> dict:
    logger.info('\n\nStart evaluating model...')

    # Probabilities
    train_probs = pipeline.predict_proba(X_train)[:, 1]
    test_probs  = pipeline.predict_proba(X_test)[:, 1]

    # Best thresholds from OOF
    best_threshold = find_best_threshold(y_train, oof_probs)

    # Predictions
    oof_train_predictions = (oof_probs >= best_threshold).astype(int)
    train_predictions  = (train_probs >= best_threshold).astype(int)
    test_predictions  = (test_probs >= best_threshold).astype(int)


    metrics = {
        # OOF
        'oof_train_accuracy': accuracy_score(y_train, oof_train_predictions),
        'oof_train_f1': f1_score(y_train, oof_train_predictions, zero_division=0),
        'oof_train_classification_report': classification_report(y_train, oof_train_predictions, zero_division=0),
        'oof_train_confusion_matrix': confusion_matrix(y_train, oof_train_predictions),
        'oof_train_roc_auc': roc_auc_score(y_train, oof_probs),

        # Train
        'train_accuracy': accuracy_score(y_train, train_predictions),
        'train_f1': f1_score(y_train, train_predictions, zero_division=0),
        'train_roc_auc': roc_auc_score(y_train, train_probs),

        # Test
        'test_accuracy':  accuracy_score(y_test,  test_predictions),
        'test_f1':  f1_score(y_test,  test_predictions,  zero_division=0),
        'test_roc_auc':  roc_auc_score(y_test,  test_probs),

        # Confusion matrix and classification report
        'train_classification_report': classification_report(y_train, train_predictions, zero_division=0),
        'test_classification_report':  classification_report(y_test,  test_predictions,  zero_division=0),
        'train_confusion_matrix': confusion_matrix(y_train, train_predictions),
        'test_confusion_matrix':  confusion_matrix(y_test,  test_predictions),

        # Best threshold
        'best_threshold': best_threshold

    }
    logger.info('\n\n\nOOF TRAIN ACCURACY: %s', metrics['oof_train_accuracy'])
    logger.info('\nOOF TRAIN F1: %s', metrics['oof_train_f1'])
    logger.info('\nOOF TRAIN ROC_AUC: %s', metrics['oof_train_roc_auc'])
    logger.info('\nOOF TRAIN CLASSIFICATION_REPORT: %s', metrics['oof_train_classification_report'])
    logger.info('\nOOF TRAIN CONFUSION_MATRIX: %s', metrics['oof_train_confusion_matrix'])


    logger.info('\n\n\nTRAIN ACCURACY: %s', metrics['train_accuracy'])
    logger.info('\nTRAIN F1: %s', metrics['train_f1'])
    logger.info('\nTRAIN ROC_AUC: %s', metrics['train_roc_auc'])


    logger.info('\n\n\nTEST ACCURACY: %s', metrics['test_accuracy'])
    logger.info('\nTEST F1: %s', metrics['test_f1'])
    logger.info('\nTEST ROC_AUC: %s', metrics['test_roc_auc'])



    logger.info('\n\n\nTRAIN CONFUSION_MATRIX: %s', metrics['train_confusion_matrix'])
    logger.info('\nTEST CONFUSION_MATRIX: %s', metrics['test_confusion_matrix'])

    logger.info('\n\nTRAIN CLASSIFICATION_REPORT: %s', metrics['train_classification_report'])
    logger.info('\nTEST CLASSIFICATION_REPORT: %s', metrics['test_classification_report'])

    logger.info('\n\nBEST THRESHOLD: %s', metrics['best_threshold'])

    logger.info('Finish evaluating model.')
    return metrics
