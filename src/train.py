import json
import os
import pickle
from pathlib import Path

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data import cat, load_data, num, split_data
from src.model import make_model


def main():
    train, _, test = split_data(load_data())
    x1, y1 = train[num + cat], train["price"]
    x2, y2 = test[num + cat], test["price"]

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
