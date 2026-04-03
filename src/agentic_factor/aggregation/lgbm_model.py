from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import lightgbm as lgb
from loguru import logger
from sklearn.model_selection import TimeSeriesSplit


class LightGBMAggregator:
    """LightGBM非线性多因子组合"""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        training_window_years: int = 3,
        early_stopping_rounds: int = 50,
    ):
        self.params = params or {
            "boosting_type": "goss",
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "max_depth": 8,
            "learning_rate": 0.05,
            "n_estimators": 1000,
            "lambda_l1": 0.1,
            "lambda_l2": 0.1,
            "subsample": 0.8,
            "feature_fraction": 0.8,
            "verbose": -1,
        }
        self.training_window_years = training_window_years
        self.early_stopping_rounds = early_stopping_rounds

        self.model: lgb.LGBMRegressor | None = None
        self.feature_names: list[str] = []
        self.is_fitted = False

    def fit(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
        validation_split: float = 0.2,
    ) -> "LightGBMAggregator":
        X, y = self._prepare_data(factors, returns)

        if X.empty or y.empty:
            raise ValueError("No valid data for training")

        self.feature_names = X.columns.tolist()

        if isinstance(X.index, pd.DatetimeIndex) or (
            isinstance(X.index, pd.MultiIndex) and X.index.names[0] == "date"
        ):
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        self.model = lgb.LGBMRegressor(**self.params)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds),
                lgb.log_evaluation(period=100),
            ],
        )

        self.is_fitted = True
        logger.info(f"LightGBM fitted with {len(self.feature_names)} features")

        return self

    def predict(
        self,
        factors: dict[str, pd.Series],
    ) -> pd.Series:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = self._prepare_features(factors)

        X = X[self.feature_names]

        predictions = self.model.predict(X)

        result = pd.Series(predictions, index=X.index, name="predicted_signal")

        return result

    def fit_predict(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
    ) -> pd.Series:
        self.fit(factors, returns)
        return self.predict(factors)

    def _prepare_data(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        X = self._prepare_features(factors)

        if isinstance(returns.index, pd.MultiIndex):
            y = returns.copy()
            y = y.dropna()
        else:
            y = returns.copy()
            y = y.dropna()

        if isinstance(X.index, pd.MultiIndex) and isinstance(y.index, pd.MultiIndex):
            common_index = X.index.intersection(y.index)
            X = X.loc[common_index]
            y = y.loc[common_index]
        elif not isinstance(X.index, pd.MultiIndex) and not isinstance(y.index, pd.MultiIndex):
            common_index = X.index.intersection(y.index)
            X = X.loc[common_index]
            y = y.loc[common_index]
        else:
            if isinstance(X.index, pd.MultiIndex):
                X = X.reset_index()
                if "stock_code" in X.columns:
                    X = X.drop(columns=["stock_code"])
                X = X.groupby("date").mean()
            common_index = X.index.intersection(y.index)
            X = X.loc[common_index]
            y = y.loc[common_index]

        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.dropna()
        y = y.loc[X.index] if len(X) > 0 else pd.Series(dtype=float)

        return X, y

    def _prepare_features(
        self,
        factors: dict[str, pd.Series],
    ) -> pd.DataFrame:
        if not factors:
            return pd.DataFrame()

        first_factor = list(factors.values())[0]
        has_multiindex = isinstance(first_factor.index, pd.MultiIndex)

        if has_multiindex:
            feature_df = pd.DataFrame()
            for name, factor in factors.items():
                if isinstance(factor.index, pd.MultiIndex):
                    feature_df[name] = factor.values
            feature_df.index = first_factor.index
            return feature_df
        else:
            feature_dfs = []
            for name, factor in factors.items():
                feature_dfs.append(pd.DataFrame({name: factor}))

            if not feature_dfs:
                return pd.DataFrame()

            X = pd.concat(feature_dfs, axis=1)
            return X

    def get_feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        importance = self.model.feature_importances_

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importance,
            }
        ).sort_values("importance", ascending=False)

        return df

    def save(self, path: str | Path) -> None:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.model.booster_.save_model(str(path))
        logger.info(f"Model saved to {path}")

    def load(self, path: str | Path) -> "LightGBMAggregator":
        path = Path(path)

        self.model = lgb.LGBMRegressor(**self.params)
        self.model._Booster = lgb.Booster(model_file=str(path))
        self.is_fitted = True

        logger.info(f"Model loaded from {path}")
        return self


class RollingLightGBMPredictor:
    """滚动训练LightGBM预测器"""

    def __init__(
        self,
        training_window_years: int = 3,
        params: dict[str, Any] | None = None,
    ):
        self.training_window_years = training_window_years
        self.params = params
        self.models: dict[str, lgb.LGBMRegressor] = {}

    def fit_predict_rolling(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
        dates: pd.DatetimeIndex | None = None,
    ) -> pd.Series:
        if isinstance(returns.index, pd.MultiIndex):
            all_dates = returns.index.get_level_values("date").unique().sort_values()
        else:
            all_dates = returns.index.sort_values()

        if dates is not None:
            all_dates = dates.intersection(all_dates)

        training_days = self.training_window_years * 252

        predictions = []

        for i, date in enumerate(all_dates):
            if i < training_days:
                continue

            train_end_idx = all_dates.get_loc(date) if hasattr(all_dates, "get_loc") else i
            train_start_idx = max(0, train_end_idx - training_days)

            train_dates = all_dates[train_start_idx:train_end_idx]

            if isinstance(returns.index, pd.MultiIndex):
                train_mask = returns.index.get_level_values("date").isin(train_dates)
                train_returns = returns[train_mask]

                train_factors = {}
                for name, factor in factors.items():
                    if isinstance(factor.index, pd.MultiIndex):
                        factor_mask = factor.index.get_level_values("date").isin(train_dates)
                        train_factors[name] = factor[factor_mask]
                    else:
                        train_factors[name] = (
                            factor.loc[train_dates]
                            if all(d in factor.index for d in train_dates)
                            else pd.Series()
                        )
            else:
                train_returns = returns.loc[train_dates]
                train_factors = {name: f.loc[train_dates] for name, f in factors.items()}

            model = LightGBMAggregator(params=self.params)
            try:
                model.fit(train_factors, train_returns)

                pred_factors = {}
                for name, factor in factors.items():
                    if isinstance(factor.index, pd.MultiIndex):
                        if date in factor.index.get_level_values("date"):
                            pred_factors[name] = factor.xs(date, level="date")
                    else:
                        if date in factor.index:
                            pred_factors[name] = factor.loc[date]

                if pred_factors:
                    pred = model.predict(pred_factors)
                    predictions.append({"date": date, "signal": pred.mean()})
            except Exception as e:
                logger.warning(f"Failed to predict for {date}: {e}")
                predictions.append({"date": date, "signal": 0.0})

        return pd.DataFrame(predictions).set_index("date")["signal"]
