import pickle

import numpy as np
import pytest

from src.model import make_model


def test_transform(model, x):
    z = model.named_steps["prep"].transform(x)
    assert z.shape[0] == len(x)
    assert z.shape[1] > 7
    assert np.isfinite(z).all()


def test_new_rows(model, x):
    rows = x.iloc[:2].copy()
    rows.loc[rows.index[0], "bedrooms"] = np.nan
    rows.loc[rows.index[1], "property_type"] = "new type"
    p = model.predict(rows)
    assert len(p) == 2
    assert np.isfinite(p).all()


def test_pickle(model, x, tmp_path):
    path = tmp_path / "model.pkl"
    with path.open("wb") as f:
        pickle.dump(model, f)
    with path.open("rb") as f:
        saved = pickle.load(f)
    np.testing.assert_allclose(model.predict(x), saved.predict(x))


@pytest.mark.parametrize("name", ["ridge", "extra_trees", "hgb_log"])
def test_models(name, x):
    model = make_model(name)
    if name == "extra_trees":
        model.set_params(model__n_estimators=3)
    if name == "hgb_log":
        model.set_params(model__regressor__max_iter=3, model__regressor__min_samples_leaf=2)
    model.fit(x, [100, 60, 200, 120, 160, 80])
    assert len(model.predict(x)) == len(x)
    assert np.isfinite(model.predict(x)).all()
