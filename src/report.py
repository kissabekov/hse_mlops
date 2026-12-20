import numpy as np
import pandas as pd


def read_preds(file):
    df = pd.read_csv(file)
    if "prediction" not in df.columns:
        raise ValueError("В CSV нужна колонка prediction.")
    if df.empty:
        raise ValueError("В CSV нет строк с предсказаниями.")

    y = pd.to_numeric(df["prediction"], errors="coerce")
    if not np.isfinite(y).all():
        raise ValueError("В prediction должны быть числа без пропусков и бесконечности.")
    return y
