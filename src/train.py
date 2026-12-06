import json
import os
import pickle
from pathlib import Path

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.data import cat, load_data, num
from src.model import make_model


def main():
    df = load_data()
    x = df[num + cat]
    y = df["price"]
    x1, x2, y1, y2 = train_test_split(x, y, test_size=0.2, random_state=17)

    model = make_model()
    model.fit(x1, y1)
    pred = model.predict(x2)
    scores = {
        "mae": float(mean_absolute_error(y2, pred)),
        "rmse": float(root_mean_squared_error(y2, pred)),
        "r2": float(r2_score(y2, pred)),
        "train_rows": len(x1),
        "test_rows": len(x2),
    }

    folder = Path(os.getenv("MODEL_DIR", "artifacts"))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "model.pkl").open("wb") as f:
        pickle.dump(model, f)
    (folder / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))
    print("Модель сохранена:", folder / "model.pkl")


if __name__ == "__main__":
    main()
