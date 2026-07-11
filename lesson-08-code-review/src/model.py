from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import json
import joblib


class TaxiFareModel:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = GradientBoostingRegressor(random_state=random_state)
        self.best_params_: dict | None = None

    def tune(self, X: pd.DataFrame, y: pd.Series) -> dict:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 5],
        }
        search = GridSearchCV(
            GradientBoostingRegressor(random_state=self.random_state),
            param_grid=param_grid,
            cv=5,
            scoring="r2",
            n_jobs=-1,
        )
        search.fit(X, y)
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_
        return search.best_params_

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        return self.model.score(X, y)

    def log_experiment(
        self,
        score: dict[str, float],
        data_path: str,
        n_rows: int,
        path: str = "experiments.jsonl",
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data_path": data_path,
            "n_rows_after_cleaning": n_rows,
            "params": self.model.get_params(),
            "best_params": self.best_params_,
            "metrics": score,
        }
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        Path("models").mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, f"models/model_{run_id}.pkl")
        record["model_path"] = f"models/model_{run_id}.pkl"

        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
