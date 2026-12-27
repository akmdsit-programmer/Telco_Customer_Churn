import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score, StratifiedKFold

from src.models.factory import build_pipeline

logger = logging.getLogger(__name__)

def compare_models(
    models: dict[str, BaseEstimator], preprocessor, cv: StratifiedKFold,
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict:
    logger.info('Start comparing models...')

    results = {}

    for name, model in models.items():
        logger.info(f'Comparing {name}...')

        pipeline = build_pipeline(preprocessor, model)

        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, n_jobs=-1,
            scoring='f1', error_score='raise'
        )

        results[name] = {
            'mean_f1': np.mean(scores),
            'std_f1': np.std(scores),
            'pipeline': pipeline
        }
        logger.info('Finished %s: F1=%s', name, np.mean(scores))
    logger.info('Finished comparing models.')
    return results


def get_best_model(results: dict) -> tuple[str, object]:
    logger.info('Start getting best model...')
    best_name = max(results, key=lambda x: results[x]['mean_f1'])
    pipeline = results[best_name]['pipeline']
    logger.info('Best model: %s (F1=%s)' , best_name, results[best_name]['mean_f1'])
    logger.info('Finished getting best model.')
    return best_name, pipeline