from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _read_who_daily_us() -> pd.DataFrame:
    df = pd.read_csv(config.WHO_DAILY_PATH)
    df.columns = [col.strip() for col in df.columns]
    df = df[df["Country_code"].astype(str).str.strip().eq("US")].copy()
    df["date"] = pd.to_datetime(df["Date_reported"])
    df = df.sort_values("date")

    for col in ["New_cases", "Cumulative_cases", "New_deaths", "Cumulative_deaths"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # New_cases and New_deaths contain blanks in WHO's file. The cumulative
    # fields are complete, so derive daily values from them and clip corrections.
    df["total_cases"] = df["Cumulative_cases"].ffill().fillna(0)
    df["total_deaths"] = df["Cumulative_deaths"].ffill().fillna(0)
    df["new_cases"] = df["New_cases"].fillna(df["total_cases"].diff()).fillna(0).clip(lower=0)
    df["new_deaths"] = df["New_deaths"].fillna(df["total_deaths"].diff()).fillna(0).clip(lower=0)

    full_dates = pd.DataFrame(
        {"date": pd.date_range(config.START_DATE, config.END_DATE, freq="D")}
    )
    out = full_dates.merge(
        df[["date", "new_cases", "new_deaths", "total_cases", "total_deaths"]],
        on="date",
        how="left",
    )
    out[["total_cases", "total_deaths"]] = out[["total_cases", "total_deaths"]].ffill().fillna(0)
    out[["new_cases", "new_deaths"]] = out[["new_cases", "new_deaths"]].fillna(0)
    return out


def _read_owid_us_vaccinations() -> pd.DataFrame:
    df = pd.read_csv(config.OWID_VACCINATIONS_PATH)
    df = df[df["iso_code"].astype(str).eq("USA")].copy()
    df["date"] = pd.to_datetime(df["date"])
    keep = [
        "date",
        "total_vaccinations",
        "people_vaccinated",
        "people_fully_vaccinated",
        "total_boosters",
        "daily_vaccinations",
        "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred",
    ]
    for col in keep:
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[keep].sort_values("date")


def _read_who_us_vaccine_uptake() -> pd.DataFrame:
    df = pd.read_csv(config.WHO_VACCINE_UPTAKE_PATH)
    df.columns = [col.strip() for col in df.columns]
    df = df[df["COUNTRY"].astype(str).str.strip().eq("USA")].copy()
    df["date"] = pd.to_datetime(df["DATE"])
    rename = {
        "COVID_VACCINE_ADM_TOT_DOSES": "who_total_vaccinations",
        "COVID_VACCINE_ADM_TOT_A1D": "who_people_vaccinated",
        "COVID_VACCINE_ADM_TOT_CPS": "who_people_fully_vaccinated",
        "COVID_VACCINE_ADM_TOT_BOOST": "who_total_boosters",
        "COVID_VACCINE_COV_TOT_A1D": "who_people_vaccinated_per_hundred",
        "COVID_VACCINE_COV_TOT_CPS": "who_people_fully_vaccinated_per_hundred",
    }
    out = df[["date", *rename.keys()]].rename(columns=rename)
    for col in out.columns:
        if col != "date":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.sort_values("date")


def build_covid_features() -> pd.DataFrame:
    covid = _read_who_daily_us()
    owid = _read_owid_us_vaccinations()
    who_vax = _read_who_us_vaccine_uptake()

    covid = covid.merge(owid, on="date", how="left")
    covid = pd.merge_asof(
        covid.sort_values("date"),
        who_vax.sort_values("date"),
        on="date",
        direction="backward",
    )

    fill_pairs = {
        "total_vaccinations": "who_total_vaccinations",
        "people_vaccinated": "who_people_vaccinated",
        "people_fully_vaccinated": "who_people_fully_vaccinated",
        "total_boosters": "who_total_boosters",
        "people_vaccinated_per_hundred": "who_people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred": "who_people_fully_vaccinated_per_hundred",
    }
    for target, fallback in fill_pairs.items():
        covid[target] = covid[target].combine_first(covid[fallback])

    vax_cols = [
        "total_vaccinations",
        "people_vaccinated",
        "people_fully_vaccinated",
        "total_boosters",
        "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred",
    ]
    covid[vax_cols] = covid[vax_cols].ffill().fillna(0)
    covid["daily_vaccinations"] = covid["daily_vaccinations"].fillna(
        covid["total_vaccinations"].diff()
    ).clip(lower=0).fillna(0)

    covid["new_cases_smoothed"] = covid["new_cases"].rolling(7, min_periods=1).mean()
    covid["new_deaths_smoothed"] = covid["new_deaths"].rolling(7, min_periods=1).mean()
    covid["case_growth_7d"] = (
        covid["new_cases_smoothed"] / covid["new_cases_smoothed"].shift(7).replace(0, np.nan) - 1
    ).replace([np.inf, -np.inf], np.nan)
    covid["death_growth_7d"] = (
        covid["new_deaths_smoothed"] / covid["new_deaths_smoothed"].shift(7).replace(0, np.nan) - 1
    ).replace([np.inf, -np.inf], np.nan)
    covid["log_new_cases"] = np.log1p(covid["new_cases_smoothed"])
    covid["log_new_deaths"] = np.log1p(covid["new_deaths_smoothed"])
    covid["vaccination_rate"] = covid["people_vaccinated_per_hundred"] / 100.0
    covid["vaccination_growth_7d"] = (
        covid["people_vaccinated"].diff(7) / covid["people_vaccinated"].shift(7).replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    covid[["case_growth_7d", "death_growth_7d", "vaccination_growth_7d"]] = covid[
        ["case_growth_7d", "death_growth_7d", "vaccination_growth_7d"]
    ].fillna(0)

    keep = [
        "date",
        "new_cases",
        "new_deaths",
        "total_cases",
        "total_deaths",
        "new_cases_smoothed",
        "new_deaths_smoothed",
        "case_growth_7d",
        "death_growth_7d",
        "log_new_cases",
        "log_new_deaths",
        "vaccination_rate",
        "vaccination_growth_7d",
        "daily_vaccinations",
        "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred",
    ]
    return covid[keep]
