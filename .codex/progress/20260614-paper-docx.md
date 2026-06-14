# DOCX Paper Draft

Date: 2026-06-14

## What Changed

Added a reproducible DOCX paper builder:

- `tools/build_paper_docx.py`

Generated paper deliverable:

- `paper/covid_pharma_stock_study_20260614.docx`

The generated DOCX is ignored by git through `paper/*.docx`; the reproducible builder remains versioned.

## Paper Contents

The paper includes:

- Abstract and research framing.
- Data and split design.
- Feature group definitions.
- Curated COVID/vaccine event table.
- Predictive modeling results.
- Neural, tree, and hybrid robustness results.
- Event-study results.
- Target-horizon and event-study robustness checks.
- Discussion, limitations, conclusion, and reproducibility appendix.

## QA

Completed:

- Built the DOCX with the bundled document Python runtime.
- Rebuilt paper-specific event-study figures under ignored `outputs/figures/paper/`.
- Ran `python -m compileall tools`.
- Ran the Documents skill accessibility audit with zero findings.
- Opened the DOCX with `python-docx` and verified the file is a valid ZIP package with 7 tables, 5 inline figures, and expected headings.

Could not complete:

- Visual render-to-PNG QA with `render_docx.py`, because LibreOffice/`soffice` is not installed or visible in this environment.

## Main Paper Message

The paper frames the project as a negative-predictability and positive-event-impact study: COVID/vaccine variables do not produce stable out-of-sample return prediction gains, but event-study windows show measurable abnormal returns around major public shock dates.
