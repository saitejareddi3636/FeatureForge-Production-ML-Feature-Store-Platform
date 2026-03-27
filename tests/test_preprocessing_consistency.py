from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.inference.contracts import FEATURE_COLUMNS
from src.training.preprocessing import build_preprocessor


def test_preprocessing_is_stable_with_column_order_changes() -> None:
    train = pd.DataFrame(
        [
            [100.0, 3, 33.3, 1.0, 2.0, 1.0, 5.0],
            [20.0, 1, 20.0, 0.0, 1.0, 1.0, 30.0],
            [50.0, 2, 25.0, -1.0, 2.0, 2.0, 14.0],
        ],
        columns=FEATURE_COLUMNS,
    )
    y = pd.Series([60.0, 10.0, 25.0])
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", RandomForestRegressor(n_estimators=10, random_state=42)),
        ]
    )
    model.fit(train, y)

    reordered = train[FEATURE_COLUMNS[::-1]]
    preds_original = model.predict(train)
    preds_reordered = model.predict(reordered)
    assert len(preds_original) == len(preds_reordered)
    assert all(abs(a - b) < 1e-6 for a, b in zip(preds_original, preds_reordered))
