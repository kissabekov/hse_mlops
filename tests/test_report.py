from io import StringIO

import pytest

from src.report import read_preds


def test_csv():
    y = read_preds(StringIO("prediction\n100\n150.5\n"))
    assert y.tolist() == [100, 150.5]


@pytest.mark.parametrize("csv", [
    "price\n100\n", "prediction\n", "prediction\ntext\n",
    "prediction\n100\nNaN\n", "prediction\ninf\n",
])
def test_bad_csv(csv):
    with pytest.raises(ValueError):
        read_preds(StringIO(csv))
