from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.config import RANDOM_STATE, N_SPLITS
from src.features.preprocessor import feature_engineering

def get_models() -> dict[str, BaseEstimator]:
    return {
        'LogisticRegression': LogisticRegression(max_iter=5000, class_weight='balanced',),
        'RandomForestClassifier': RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced',),
        'XGBClassifier': XGBClassifier(random_state=RANDOM_STATE, scale_pos_weight=3, verbosity=0),
        'LGBMClassifier': LGBMClassifier(random_state=RANDOM_STATE, class_weight='balanced', verbose=-1),
        'CatBoostClassifier': CatBoostClassifier(
            random_state=RANDOM_STATE,
            auto_class_weights='Balanced',
            verbose=0,
            allow_writing_files=False
        ),
    }

def build_pipeline(preprocessor: ColumnTransformer, model: BaseEstimator) -> Pipeline:
    return Pipeline([
        ('features', feature_engineering),
        ('preprocessor', preprocessor),
        ('model', model)
    ])

def get_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)