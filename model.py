import re
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

grid_df = pd.read_csv('gridvolt_substation_load.csv')
payshield_df = pd.read_csv('payshield_transaction_risk.csv')
shop_df = pd.read_csv('shopsphere_shopper_profiles.csv')



class CleanFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, track):
        self.track = track

    def _number(self, series):
        s = series.astype("string").str.strip()
        s = s.str.replace(",", ".", regex=False)
        s = s.str.replace(r"[$£€]", "", regex=True)
        s = s.str.replace(r"(?i)\b(?:mw|units?|usd|km|mins?)\b", "", regex=True)
        s = s.str.replace(r"[^0-9eE.+\-]", "", regex=True)
        return pd.to_numeric(s, errors="coerce")

    def _binary(self, series):
        mapping = {
            "1": 1.0, "1.0": 1.0, "true": 1.0, "yes": 1.0,
            "y": 1.0, "0": 0.0, "0.0": 0.0, "false": 0.0,
            "no": 0.0, "n": 0.0
        }
        return series.astype("string").str.strip().str.lower().map(mapping)

    def _prepare(self, X):
        X = X.copy()
        X.columns = X.columns.astype(str)
        id_columns = {
            "grid": ["record_id"],
            "pay": ["txn_id"],
            "shop": ["shopper_id"]
        }[self.track]
        X = X.drop(columns=[c for c in id_columns if c in X.columns], errors="ignore")

        categorical = {
            "grid": ["substation_zone"],
            "pay": ["merchant_category"],
            "shop": ["preferred_channel", "loyalty_tier"]
        }[self.track]
        binary = {
            "grid": ["is_weekend"],
            "pay": ["is_cross_border"],
            "shop": []
        }[self.track]

        for col in categorical:
            if col not in X:
                X[col] = np.nan
            X[col] = (X[col].astype("string").str.strip().str.lower()
                      .replace(["", "na", "nan", "null", "none", "--", "unknown", "n/a"], np.nan))

        for col in binary:
            if col not in X:
                X[col] = np.nan
            X[col] = self._binary(X[col])

        for col in X.columns:
            if col not in categorical and col not in binary:
                X[col] = self._number(X[col])

        if self.track == "grid":
            numeric = [
                "ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2",
                "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day"
            ]
            for c in numeric:
                if c not in X:
                    X[c] = np.nan
            temp = X["ambient_temp_c"]
            hour = X["hour_of_day"]
            X["temperature_squared"] = temp ** 2
            X["temperature_abs"] = temp.abs()
            X["temp_humidity_interaction"] = temp * X["relative_humidity_pct"]
            X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
            X["weekend_activity"] = X["is_weekend"] * X["industrial_activity_index"]

        elif self.track == "pay":
            numeric = [
                "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h",
                "geo_distance_km", "device_trust_score", "ip_proxy_risk_index",
                "account_age_days", "failed_auth_attempts"
            ]
            for c in numeric:
                if c not in X:
                    X[c] = np.nan
            amount = X["txn_amount_usd"].clip(lower=0)
            X["log_txn_amount"] = np.log1p(amount)
            X["log_geo_distance"] = np.log1p(X["geo_distance_km"].clip(lower=0))
            X["log_account_age"] = np.log1p(X["account_age_days"].clip(lower=0))
            X["velocity_ratio"] = X["txn_velocity_1h"] / (X["txn_velocity_24h"] + 1)
            X["auth_amount_interaction"] = X["failed_auth_attempts"] * X["log_txn_amount"]
            X["device_proxy_interaction"] = X["device_trust_score"] * X["ip_proxy_risk_index"]

        else:
            numeric = [
                "annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd",
                "days_since_last_order", "discount_affinity_pct", "return_rate_pct",
                "app_session_mins_wk"
            ]
            for c in numeric:
                if c not in X:
                    X[c] = np.nan
            X["log_annual_spend"] = np.log1p(X["annual_spend_usd"].clip(lower=0))
            X["log_basket_size"] = np.log1p(X["avg_basket_size_usd"].clip(lower=0))
            X["spend_per_order"] = X["annual_spend_usd"] / (X["purchase_frequency_yr"] + 1)

        for c in categorical:
            X[c] = X[c].fillna("missing").astype(str)

        for c in X.columns:
            if c not in categorical:
                X[c] = pd.to_numeric(X[c], errors="coerce")

        return X

    def fit(self, X, y=None):
        data = self._prepare(X)
        self.columns_ = list(data.columns)
        self.categorical_ = data.select_dtypes(include=["object", "string"]).columns.tolist()
        self.numeric_ = [c for c in self.columns_ if c not in self.categorical_]
        self.lower_ = {}
        self.upper_ = {}
        for c in self.numeric_:
            values = data[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(values):
                self.lower_[c] = values.quantile(0.005)
                self.upper_[c] = values.quantile(0.995)
            else:
                self.lower_[c] = np.nan
                self.upper_[c] = np.nan
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        numeric_data = data[self.numeric_].replace([np.inf, -np.inf], np.nan)
        self.imputer_.fit(numeric_data)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.categorical_:
            self.encoder_.fit(data[self.categorical_])
        return self

    def transform(self, X):
        data = self._prepare(X)
        data = data.reindex(columns=self.columns_, fill_value=np.nan)
        if self.categorical_:
            for c in self.categorical_:
                data[c] = data[c].fillna("missing").astype(str)
            cat = self.encoder_.transform(data[self.categorical_])
        else:
            cat = np.empty((len(data), 0))
        numeric_data = data[self.numeric_].replace([np.inf, -np.inf], np.nan).copy()
        for c in self.numeric_:
            lo, hi = self.lower_[c], self.upper_[c]
            if pd.notna(lo) and pd.notna(hi):
                numeric_data[c] = numeric_data[c].clip(lo, hi)
        num = self.imputer_.transform(numeric_data)
        return np.hstack([num, cat]).astype(float)


def _clean_target(y, suffix=None):
    s = pd.Series(y).astype("string").str.strip()
    if suffix:
        s = s.str.replace(suffix, "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    s = s.str.replace(r"[$£€]", "", regex=True)
    s = s.str.replace(r"[^0-9eE.+\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def train_gridvolt(X_train: pd.DataFrame, y_train: pd.Series):
    y = _clean_target(y_train, "MW")
    valid = y.notna() & np.isfinite(y)
    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(float)
    prep = CleanFeatures("grid")
    Xp = prep.fit_transform(X)
    estimator = HistGradientBoostingRegressor(
        learning_rate=0.06, max_iter=350, max_leaf_nodes=31,
        l2_regularization=2.0, loss="squared_error", random_state=42
    )
    estimator.fit(Xp, y)
    return {"preprocessor": prep, "estimator": estimator}


def predict_gridvolt(model, X_test: pd.DataFrame) -> np.ndarray:
    Xp = model["preprocessor"].transform(X_test)
    preds = model["estimator"].predict(Xp)
    return np.asarray(preds, dtype=float).reshape(-1)


def train_payshield(X_train: pd.DataFrame, y_train: pd.Series):
    y = _clean_target(y_train)
    valid = y.isin([0, 1])
    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(int).to_numpy()

    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    prep_val = CleanFeatures("pay")
    X_fit_p = prep_val.fit_transform(X_fit)
    X_val_p = prep_val.transform(X_val)
    weights = np.ones(len(y_fit), dtype=float)
    val_model = HistGradientBoostingClassifier(
        learning_rate=0.07, max_iter=250, max_leaf_nodes=25,
        l2_regularization=2.0, random_state=42
    )
    val_model.fit(X_fit_p, y_fit, sample_weight=weights)
    probabilities = val_model.predict_proba(X_val_p)[:, 1]

    thresholds = np.arange(0.10, 0.81, 0.02)
    scores = [f1_score(y_val, (probabilities >= t).astype(int), zero_division=0)
              for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(scores))])

    prep = CleanFeatures("pay")
    Xp = prep.fit_transform(X)
    final_model = HistGradientBoostingClassifier(
        learning_rate=0.07, max_iter=250, max_leaf_nodes=25,
        l2_regularization=2.0, random_state=42
    )
    weights_full = np.ones(len(y), dtype=float)
    final_model.fit(Xp, y, sample_weight=weights_full)
    return {"preprocessor": prep, "estimator": final_model, "threshold": best_threshold}


def predict_payshield(model, X_test: pd.DataFrame) -> np.ndarray:
    Xp = model["preprocessor"].transform(X_test)
    probabilities = model["estimator"].predict_proba(Xp)[:, 1]
    return (probabilities >= model["threshold"]).astype(int).reshape(-1)


def train_shopsphere(X_train: pd.DataFrame):
    prep = CleanFeatures("shop")
    Xp = prep.fit_transform(X_train)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xp)
    clusterer = KMeans(n_clusters=5, n_init=20, random_state=42)
    clusterer.fit(Xs)
    return {"preprocessor": prep, "scaler": scaler, "clusterer": clusterer}


def predict_shopsphere(model, X_test: pd.DataFrame) -> np.ndarray:
    Xp = model["preprocessor"].transform(X_test)
    Xs = model["scaler"].transform(Xp)
    return model["clusterer"].predict(Xs).astype(int).reshape(-1)
