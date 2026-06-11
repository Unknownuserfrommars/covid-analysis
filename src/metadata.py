from __future__ import annotations

import pandas as pd


def company_exposure_table() -> pd.DataFrame:
    rows = [
        ("MRNA", "Moderna", "vaccine-focused biotech", 3, 0, "low", "US"),
        ("BNTX", "BioNTech", "vaccine-focused biotech", 3, 0, "low", "Europe/US-listed"),
        ("PFE", "Pfizer", "large pharma vaccine", 2, 1, "high", "US"),
        ("JNJ", "Johnson & Johnson", "large diversified pharma", 1, 0, "high", "US"),
        ("AZN", "AstraZeneca", "large pharma vaccine", 2, 0, "high", "Europe/US-listed"),
        ("NVAX", "Novavax", "vaccine-focused biotech", 3, 0, "low", "US"),
        ("GILD", "Gilead Sciences", "treatment-related pharma", 0, 2, "medium", "US"),
        ("MRK", "Merck", "non-vaccine comparison pharma", 0, 0, "high", "US"),
        ("ABBV", "AbbVie", "non-vaccine comparison pharma", 0, 0, "high", "US"),
        ("BMY", "Bristol Myers Squibb", "non-vaccine comparison pharma", 0, 0, "high", "US"),
        ("LLY", "Eli Lilly", "non-vaccine comparison pharma", 0, 0, "high", "US"),
    ]
    columns = [
        "Ticker",
        "Company_Name",
        "Company_Group",
        "Vaccine_Exposure",
        "Treatment_Exposure",
        "Diversification_Level",
        "Market_Region",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df["diversification_level_encoded"] = df["Diversification_Level"].map(
        {"low": 0, "medium": 1, "high": 2}
    )
    df["market_region_encoded"] = df["Market_Region"].map({"US": 0, "Europe/US-listed": 1})
    return df


def event_table() -> pd.DataFrame:
    rows = [
        ("2020-03-11", "WHO declares COVID-19 a global pandemic", "pandemic", "all", "negative_or_uncertain", 3),
        ("2020-11-09", "Pfizer/BioNTech announce strong vaccine efficacy result", "vaccine_result", "PFE,BNTX", "positive", 3),
        ("2020-12-11", "FDA authorizes Pfizer-BioNTech COVID vaccine for emergency use", "vaccine_authorization", "PFE,BNTX", "positive", 3),
        ("2020-12-18", "FDA authorizes Moderna COVID vaccine for emergency use", "vaccine_authorization", "MRNA", "positive", 3),
        ("2021-02-27", "FDA authorizes Johnson & Johnson COVID vaccine for emergency use", "vaccine_authorization", "JNJ", "positive", 2),
        ("2021-08-23", "FDA fully approves Pfizer-BioNTech COVID vaccine", "vaccine_approval", "PFE,BNTX", "positive", 2),
        ("2021-11-26", "WHO classifies Omicron as a variant of concern", "variant", "all", "negative_or_uncertain", 2),
    ]
    columns = [
        "event_date",
        "event_name",
        "event_type",
        "affected_company",
        "event_direction",
        "event_importance",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df

