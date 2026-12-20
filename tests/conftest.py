import pandas as pd
import pytest

from src.model import make_model


@pytest.fixture
def x():
    return pd.DataFrame({
        "latitude": [51.5, 51.4, 51.6, 51.5, 51.3, 51.4],
        "longitude": [-0.1, -0.2, 0.1, -0.1, -0.2, 0.0],
        "accommodates": [2, 1, 4, 2, 3, 2],
        "bathrooms": [1, 1, 2, 1, 1, 1],
        "bedrooms": [1, 1, 2, 1, 2, 1],
        "beds": [1, 1, 3, None, 2, 1],
        "minimum_nights": [1, 2, 1, 3, 1, 2],
        "neighbourhood_cleansed": ["A", "B", "A", "B", "A", "B"],
        "property_type": ["flat", "room", "flat", "flat", "flat", "room"],
        "room_type": ["entire", "private", "entire", "entire", "entire", "private"],
    })


@pytest.fixture
def model(x):
    y = [100, 60, 200, 120, 160, 80]
    return make_model("ridge").fit(x, y)
