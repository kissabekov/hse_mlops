import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import cat, num


def get_models():
    return {
        "ridge": Ridge(alpha=10),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=3,
            random_state=17, n_jobs=2,
        ),
        "hgb_log": TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(
                max_iter=180, learning_rate=0.07, max_leaf_nodes=15,
                l2_regularization=2, random_state=17,
            ),
            func=np.log1p, inverse_func=np.expm1,
        ),
    }


def make_model(name="hgb_log"):
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    return Pipeline([("prep", prep), ("model", get_models()[name])])
