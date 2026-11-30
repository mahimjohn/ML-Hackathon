import pandas as pd
import numpy as np

def clean_number(s):
    s = s.astype(str).str.strip().str.lower()
    s = s.str.replace(r",0$", "", regex=True)
    s = s.str.replace("$", "", regex=False)
    s = s.str.replace("mw", "", regex=False)
    s = s.str.replace("units", "", regex=False)
    s = s.str.replace(",", ".", regex=False)
    s = s.str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

def clean_category(s):
    s = s.astype(str).str.strip().str.lower()
    s = s.replace(["", "nan", "none", "null", "na", "n/a", "--",
                   "unknown", "missing", "tbd", "error", "corrupt_sensor",
                   "err_read"], np.nan)
    return s

def clean_data(df, numeric_cols, categorical_cols, binary_cols=None,
               target=None, physical_bounds=None):
    df = df.drop_duplicates().copy()
    binary_cols = binary_cols or []
    physical_bounds = physical_bounds or {}

    for col in numeric_cols:
        df[col] = clean_number(df[col])
        if col in physical_bounds:
            low, high = physical_bounds[col]
            df[col] = df[col].clip(lower=low, upper=high)
        df[col] = df[col].clip(df[col].quantile(0.012),
                               df[col].quantile(0.988))
        df[col] = df[col].fillna(df[col].median())

    binary_map = {
        "1": 1, "1.0": 1, "yes": 1, "true": 1, "y": 1,
        "0": 0, "0.0": 0, "no": 0, "false": 0, "n": 0
    }
    for col in binary_cols:
        df[col] = df[col].astype(str).str.strip().str.lower().map(binary_map)
        df[col] = df[col].fillna(df[col].mode()[0] if df[col].notna().any() else 0)

    for col in categorical_cols:
        df[col] = clean_category(df[col])
        df[col] = df[col].fillna(df[col].mode()[0] if df[col].notna().any() else "unknown")

    if target:
        df[target] = clean_number(df[target])
        df = df[df[target].notna()].copy()
        if target == "risk_flag":
            df = df[df[target].isin([0, 1])].copy()
            df[target] = df[target].astype(int)

    return df.reset_index(drop=True)


# 1. GridVolt
grid = pd.read_csv("gridvolt_substation_load.csv")
grid = clean_data(
    grid,
    numeric_cols=[
        "ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2",
        "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day"
    ],
    categorical_cols=["substation_zone"],
    binary_cols=["is_weekend"],
    target="peak_load_mw",
    physical_bounds={
        "relative_humidity_pct": (0, 100),
        "solar_irradiance_wm2": (0, 1500),
        "power_factor": (0.5, 1),
        "hour_of_day": (0, 23)
    }
)
grid.drop(columns=["record_id"], errors="ignore").to_csv(
    "cleaned_gridvolt.csv", index=False
)


# 2. PayShield
pay = pd.read_csv("payshield_transaction_risk.csv")
pay = clean_data(
    pay,
    numeric_cols=[
        "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h",
        "geo_distance_km", "device_trust_score", "ip_proxy_risk_index",
        "account_age_days", "failed_auth_attempts"
    ],
    categorical_cols=["merchant_category"],
    binary_cols=["is_cross_border"],
    target="risk_flag",
    physical_bounds={
        "txn_amount_usd": (0, None),
        "txn_velocity_1h": (0, None),
        "txn_velocity_24h": (0, None),
        "geo_distance_km": (0, None),
        "device_trust_score": (0, 100),
        "ip_proxy_risk_index": (0, 1),
        "account_age_days": (0, None),
        "failed_auth_attempts": (0, 10)
    }
)
pay.drop(columns=["txn_id"], errors="ignore").to_csv(
    "cleaned_payshield.csv", index=False
)


# 3. ShopSphere
shop = pd.read_csv("shopsphere_shopper_profiles.csv")
shop = clean_data(
    shop,
    numeric_cols=[
        "annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd",
        "days_since_last_order", "discount_affinity_pct", "return_rate_pct",
        "app_session_mins_wk"
    ],
    categorical_cols=["preferred_channel", "loyalty_tier"],
    physical_bounds={
        "annual_spend_usd": (0, None),
        "purchase_frequency_yr": (0, None),
        "avg_basket_size_usd": (0, None),
        "days_since_last_order": (1, 365),
        "discount_affinity_pct": (0, 100),
        "return_rate_pct": (0, 100),
        "app_session_mins_wk": (0, None)
    }
)
shop.drop(columns=["shopper_id"], errors="ignore").to_csv(
    "cleaned_shopsphere.csv", index=False
)

print("All three datasets cleaned and saved successfully.")
print("GridVolt:", grid.shape)
print("PayShield:", pay.shape)
print("ShopSphere:", shop.shape)
