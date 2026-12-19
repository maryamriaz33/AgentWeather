import numpy as np
import pandas as pd

TARGET_BASES = ["aqi", "temp_owm", "humidity_owm", "wind_speed", "uv_index", "precip_mm"]

def add_features(df):
    df = df.copy()
    idx = df.index
    df["hour"], df["day"], df["month"], df["dayofweek"] = idx.hour, idx.day, idx.month, idx.dayofweek
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    rad = np.deg2rad(df["wind_deg"])
    df["wind_u"], df["wind_v"] = -df["wind_speed"] * np.sin(rad), -df["wind_speed"] * np.cos(rad)
    for c in TARGET_BASES:
        df[f"{c}_diff1"], df[f"{c}_diff3"] = df[c].diff(1), df[c].diff(3)
        df[f"{c}_roll6_mean"], df[f"{c}_roll24_mean"] = df[c].rolling(6).mean(), df[c].rolling(24).mean()
        df[f"{c}_roll24_std"], df[f"{c}_lag24"] = df[c].rolling(24).std(), df[c].shift(24)
    return df