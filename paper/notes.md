# Paper Notes

## Methodology Notes

- Use an unbalanced daily panel because `MRNA` and `BNTX` do not have full 2018 trading histories.
- Compute stock features within each ticker only.
- Use adjusted close for returns and future target construction.
- Merge COVID variables onto trading days using calendar date values available on or before each trading day.
- Use time-based train/validation/test splits.

## Current Data Sources

- Stock and ETF prices: Yahoo Finance chart API via local downloader.
- U.S. cases and deaths: WHO global daily COVID data.
- U.S. vaccination: OWID daily vaccination data, with WHO monthly vaccine uptake as a fallback extension after OWID's daily U.S. series ends.
- Events: manually curated COVID/vaccine milestones.
- Company exposure: manually curated labels.

