import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score


numeric_columns = {
    "gridvolt": ["ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2", "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day", "is_weekend"],
    "payshield": ["txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h", "geo_distance_km", "device_trust_score", "ip_proxy_risk_index", "account_age_days", "failed_auth_attempts", "is_cross_border"],
    "shopsphere": ["annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd", "days_since_last_order", "discount_affinity_pct", "return_rate_pct", "app_session_mins_wk"]
}


categorical_columns = {
    "gridvolt": ["substation_zone"],
    "payshield": ["merchant_category"],
    "shopsphere": ["preferred_channel", "loyalty_tier"]
}


id_columns = {
    "gridvolt": ["record_id"],
    "payshield": ["txn_id"],
    "shopsphere": ["shopper_id"]
}


def clean_data(data, track):

    data = data.copy()

    data = data.drop(columns=id_columns[track], errors="ignore")

    for col in categorical_columns[track]:
        if col in data:
            data[col] = data[col].astype("string").str.strip().str.lower()
            data[col] = data[col].replace(["", "na", "nan", "null", "--", "unknown", "none"], np.nan)

    for col in ["is_weekend", "is_cross_border"]:
        if col in data:
            data[col] = data[col].astype("string").str.strip().str.lower()
            data[col] = data[col].replace({
                "yes": "1",
                "true": "1",
                "1.0": "1",
                "no": "0",
                "false": "0",
                "0.0": "0"
            })

    for col in numeric_columns[track]:
        if col in data:
            values = data[col].astype("string").str.strip()
            values = values.str.replace(r",0$", "", regex=True)
            values = values.str.replace(",", ".", regex=False)
            values = values.str.replace(r"[^0-9.\-]", "", regex=True)
            data[col] = pd.to_numeric(values, errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)

    return data


def create_preprocessor(track):

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric_columns[track]),
        ("cat", cat_pipeline, categorical_columns[track])
    ])

    return preprocessor


def train_gridvolt(X_train, y_train):

    X_train = clean_data(X_train, "gridvolt")

    y_train = pd.to_numeric(
        y_train.astype("string").str.replace("MW", "", regex=False).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce"
    )

    valid = y_train.notna()

    X_train = X_train.loc[valid].reset_index(drop=True)
    y_train = y_train.loc[valid].reset_index(drop=True)

    model = Pipeline([
        ("preprocessor", create_preprocessor("gridvolt")),
        ("model", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    return model


def predict_gridvolt(model, X_test):

    X_test = clean_data(X_test, "gridvolt")

    predictions = model.predict(X_test)

    return np.asarray(predictions, dtype=float).reshape(-1)


def train_payshield(X_train, y_train):

    X_train = clean_data(X_train, "payshield")
    y_train = pd.to_numeric(y_train, errors="coerce")

    valid = y_train.notna()

    X_train = X_train.loc[valid].reset_index(drop=True)
    y_train = y_train.loc[valid].astype(int).reset_index(drop=True)

    threshold = 0.5

    if y_train.nunique() > 1 and y_train.value_counts().min() >= 2:

        X_part, X_valid, y_part, y_valid = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=42,
            stratify=y_train
        )

        temp_model = Pipeline([
            ("preprocessor", create_preprocessor("payshield")),
            ("model", RandomForestClassifier(
                n_estimators=250,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            ))
        ])

        temp_model.fit(X_part, y_part)

        probabilities = temp_model.predict_proba(X_valid)[:, 1]
        best_score = -1

        for i in np.arange(0.10, 0.81, 0.02):

            predictions = (probabilities >= i).astype(int)

            score = f1_score(y_valid, predictions, zero_division=0)

            if score > best_score:
                best_score = score
                threshold = i

    model = Pipeline([
        ("preprocessor", create_preprocessor("payshield")),
        ("model", RandomForestClassifier(
            n_estimators=400,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    return {
        "model": model,
        "threshold": threshold
    }


def predict_payshield(model, X_test):

    X_test = clean_data(X_test, "payshield")

    probabilities = model["model"].predict_proba(X_test)[:, 1]

    predictions = (probabilities >= model["threshold"]).astype(int)

    return predictions.reshape(-1)


def train_shopsphere(X_train):

    X_train = clean_data(X_train, "shopsphere")

    model = Pipeline([
        ("preprocessor", create_preprocessor("shopsphere")),
        ("model", KMeans(
            n_clusters=5,
            n_init=20,
            random_state=42
        ))
    ])

    model.fit(X_train)

    return model


def predict_shopsphere(model, X_test):

    X_test = clean_data(X_test, "shopsphere")

    predictions = model.predict(X_test)

    return np.asarray(predictions, dtype=int).reshape(-1)
