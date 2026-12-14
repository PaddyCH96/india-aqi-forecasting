"""Compare persistence and two direct XGBoost models on historical Delhi AQI."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from lib.backtesting import make_direct_dataset
from lib.db import get_engine, load_city_pollutants
from lib.feature_engineering import build_feature_pipeline
from lib.ml_pipeline import get_feature_names, prepare_ml_data
from lib.model_training import train_xgboost

CITY = "Delhi"
HORIZONS = (1, 3)
FOLDS = 4
BLOCK_DAYS = 90
WEATHER_LAG_DAYS = 7
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_COLUMNS = (
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
)


def download_weather(path, start, end):
    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": 28.6139,
            "longitude": 77.2090,
            "start_date": start.date().isoformat(),
            "end_date": end.date().isoformat(),
            "daily": ",".join(WEATHER_COLUMNS),
            "models": "era5",
            "timezone": "Asia/Kolkata",
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload:
        raise ValueError("Open-Meteo response does not contain daily data")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def read_weather(path):
    payload = json.loads(path.read_bytes())
    weather = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    weather["date"] = pd.to_datetime(weather["date"], format="%Y-%m-%d")
    weather = weather.set_index("date", verify_integrity=True)
    return weather.loc[:, list(WEATHER_COLUMNS)].astype(float)


def daily_history():
    engine = get_engine()
    try:
        daily = load_city_pollutants(engine, CITY, use_synthetic=False)
    finally:
        engine.dispose()
    if daily.empty:
        raise ValueError("No observed Delhi CPCB data")
    daily = daily.set_index("date", verify_integrity=True).sort_index().asfreq("D")
    daily["city"] = CITY
    return daily


def evaluate_horizon(features, base_columns, weather_columns, horizon):
    all_columns = base_columns + weather_columns
    X, y = make_direct_dataset(features, "aqi", horizon, all_columns)
    dates = features["date"].loc[y.index]
    target_dates = dates + pd.Timedelta(days=horizon)
    test_end = features["date"].iloc[-1] - pd.Timedelta(days=max(HORIZONS) - 1)
    first_block = test_end - pd.Timedelta(days=FOLDS * BLOCK_DAYS)

    scored_blocks = []
    for fold in range(FOLDS):
        start = first_block + pd.Timedelta(days=fold * BLOCK_DAYS)
        end = start + pd.Timedelta(days=BLOCK_DAYS)
        train = target_dates < start
        test = dates.ge(start) & dates.lt(end)
        if train.sum() < 540 or test.sum() < 60:
            raise ValueError(f"Insufficient AQI coverage for {horizon} days, fold {fold + 1}")

        scored = pd.DataFrame({
            "origin": dates[test],
            "target_date": target_dates[test],
            "actual": y[test],
            "persistence": X.loc[test, "aqi_at_origin"],
            "weather_available": X.loc[test, weather_columns].notna().all(axis=1),
            "fold": fold + 1,
        })

        for name, columns in (("aqi_only", base_columns), ("aqi_weather", all_columns)):
            X_train, X_test, y_train, y_test = prepare_ml_data(
                X.loc[train, columns], y[train], X.loc[test, columns], y[test]
            )
            result = train_xgboost(X_train, y_train, X_test, y_test, params={"n_jobs": 2})
            scored[name] = result["predictions"].clip(min=0)
        scored_blocks.append(scored)

    return pd.concat(scored_blocks, ignore_index=True)


def summarize(scored):
    model_columns = ["persistence", "aqi_only", "aqi_weather"]
    absolute_errors = scored[model_columns].sub(scored["actual"], axis=0).abs()
    by_fold = absolute_errors.groupby(scored["fold"]).mean()
    mae = absolute_errors.mean()
    gains = {
        column: float(100 * (mae[column] - mae["aqi_weather"]) / mae[column])
        for column in ("persistence", "aqi_only")
    }
    wins = by_fold["aqi_weather"].lt(by_fold["persistence"]) & by_fold["aqi_weather"].lt(
        by_fold["aqi_only"]
    )
    return {
        "n": len(scored),
        "origin_start": scored["origin"].min().date().isoformat(),
        "origin_end": scored["origin"].max().date().isoformat(),
        "weather_complete_n": int(scored["weather_available"].sum()),
        "mae": {name: round(float(value), 4) for name, value in mae.items()},
        "weather_mae_improvement_pct": {name: round(value, 4) for name, value in gains.items()},
        "fold_mae": by_fold.round(4).to_dict(orient="index"),
        "folds_beating_both": int(wins.sum()),
        "candidate_for_integration": bool(wins.all()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-file", type=Path, required=True,
                        help="Saved Open-Meteo JSON. Downloaded only if the path does not exist.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    daily = daily_history()
    if not args.weather_file.exists():
        download_weather(
            args.weather_file,
            daily.index.min() - pd.Timedelta(days=WEATHER_LAG_DAYS),
            daily.index.max() - pd.Timedelta(days=WEATHER_LAG_DAYS),
        )
    weather = read_weather(args.weather_file)
    weather.index += pd.Timedelta(days=WEATHER_LAG_DAYS)
    features = build_feature_pipeline(daily.reset_index())
    features["aqi_at_origin"] = features["aqi"]
    features = features.reset_index(drop=True)
    base_columns = get_feature_names(features)
    features = features.join(weather, on="date", validate="one_to_one")
    weather_columns = list(WEATHER_COLUMNS)
    if features[weather_columns].notna().all(axis=1).mean() < 0.9:
        raise ValueError("Complete weather rows cover less than 90% of the AQI calendar")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "city": CITY,
        "weather_source": WEATHER_URL,
        "weather_model": "ERA5",
        "weather_lag_days": WEATHER_LAG_DAYS,
        "weather_sha256": hashlib.sha256(args.weather_file.read_bytes()).hexdigest(),
        "horizons": {},
    }
    for horizon in HORIZONS:
        scored = evaluate_horizon(features, base_columns, weather_columns, horizon)
        report["horizons"][str(horizon)] = summarize(scored)
        scored.to_csv(args.output_dir / f"delhi-{horizon}d-predictions.csv", index=False)

    output = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "delhi-weather-results.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
