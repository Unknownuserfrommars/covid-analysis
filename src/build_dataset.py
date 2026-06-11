from __future__ import annotations

import pandas as pd

from . import config
from .covid_data import build_covid_features
from .feature_engineering import add_event_features, build_price_features
from .metadata import company_exposure_table, event_table


def assign_split(date_series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(date_series)
    return pd.Series(
        pd.Categorical(
            [
                "train"
                if d <= pd.Timestamp(config.TRAIN_END)
                else "validation"
                if d <= pd.Timestamp(config.VALIDATION_END)
                else "test"
                for d in dates
            ],
            categories=["train", "validation", "test"],
            ordered=True,
        ),
        index=date_series.index,
    )


def main() -> None:
    config.ensure_directories()

    if not config.RAW_PRICE_PATH.exists():
        raise FileNotFoundError(
            f"Missing price file: {config.RAW_PRICE_PATH}. "
            "Run tools/download_prices_yahoo_chart.py first."
        )

    exposure = company_exposure_table()
    events = event_table()
    covid = build_covid_features()

    exposure.to_csv(config.EXTERNAL_DIR / "company_exposure.csv", index=False)
    events.to_csv(config.EXTERNAL_DIR / "covid_events.csv", index=False)
    covid.to_csv(config.PROCESSED_DIR / "covid_us_features.csv", index=False)

    raw_prices = pd.read_csv(config.RAW_PRICE_PATH)
    panel, market = build_price_features(raw_prices)
    panel = add_event_features(panel, events, window=2)
    panel = panel.merge(covid, left_on="Date", right_on="date", how="left").drop(columns=["date"])
    panel = panel.merge(exposure, on="Ticker", how="left")
    panel["split"] = assign_split(panel["Date"])

    rename = {
        "Vaccine_Exposure": "vaccine_exposure",
        "Treatment_Exposure": "treatment_exposure",
    }
    panel = panel.rename(columns=rename)

    required_model_columns = [
        "target_next_5d_return",
        "return_1d",
        "return_3d",
        "return_5d",
        "return_10d",
        "return_20d",
        "volatility_5d",
        "volatility_10d",
        "volatility_20d",
        "ma_ratio_5d",
        "ma_ratio_10d",
        "ma_ratio_20d",
        "volume_change_1d",
        "volume_change_5d",
        "SPY_return_1d",
        "SPY_return_5d",
        "QQQ_return_1d",
        "QQQ_return_5d",
        "XLV_return_1d",
        "XLV_return_5d",
        "new_cases_smoothed",
        "new_deaths_smoothed",
        "case_growth_7d",
        "death_growth_7d",
        "log_new_cases",
        "log_new_deaths",
        "vaccination_rate",
    ]
    modeling = panel.dropna(subset=required_model_columns).copy()
    modeling = modeling.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    market.to_csv(config.PROCESSED_DIR / "market_features.csv", index=False)
    panel.to_csv(config.PROCESSED_DIR / "price_market_features.csv", index=False)
    modeling.to_csv(config.PROCESSED_DIR / "modeling_dataset.csv", index=False)

    summary = pd.DataFrame(
        [
            ("modeling_rows", len(modeling)),
            ("tickers", modeling["Ticker"].nunique()),
            ("start_date", modeling["Date"].min()),
            ("end_date", modeling["Date"].max()),
            ("train_rows", int((modeling["split"] == "train").sum())),
            ("validation_rows", int((modeling["split"] == "validation").sum())),
            ("test_rows", int((modeling["split"] == "test").sum())),
            ("missing_covid_rows", int(modeling["new_cases_smoothed"].isna().sum())),
            ("missing_market_rows", int(modeling[["SPY_return_1d", "QQQ_return_1d", "XLV_return_1d"]].isna().any(axis=1).sum())),
        ],
        columns=["metric", "value"],
    )
    summary.to_csv(config.TABLES_DIR / "dataset_summary.csv", index=False)

    print("Built first modeling dataset")
    print(summary.to_string(index=False))
    print()
    print("Rows by ticker:")
    print(modeling.groupby("Ticker").size().to_string())
    print()
    print("Rows by split:")
    print(modeling.groupby("split", observed=False).size().to_string())


if __name__ == "__main__":
    main()
