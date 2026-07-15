# Design v2 — Architecture & Sensitivity Diagram

Companion to [`design_v2_volatility_and_evaluation.md`](./design_v2_volatility_and_evaluation.md).

The neural sequence models (LSTM / GRU / Transformer) are kept **as an explicit robustness leg** — they ride the same targets, feature groups, splits, and evaluation as the primary models, so "does a high-capacity model change the conclusion?" is answered inside the same harness rather than as a separate study.

---

## 1. Overall model flow

```mermaid
flowchart TD
    %% ---------- DATA ----------
    subgraph DATA["1 - Data (daily OHLCV only)"]
        P["Pharma OHLCV<br/>11 tickers 2018-2023"]
        M["Market ETFs<br/>SPY / QQQ / XLV"]
        C["COVID severity<br/>WHO cases/deaths + OWID vax"]
        E["Event table<br/>pandemic / vaccine milestones"]
        X["Exposure labels<br/>vaccine / treatment"]
    end

    %% ---------- FEATURES ----------
    subgraph FEAT["2 - Feature engineering"]
        FP["Price features<br/>returns, vol, ma_ratio, volume"]
        FRV["Realized vol per day<br/>Garman-Klass / Parkinson<br/>+ HAR terms 1d/5d/22d"]
        FM["Market features<br/>+ SPY/XLV realized vol"]
        FC["COVID features<br/>case/death growth, log, vax rate"]
        FE["Event-window + exposure features"]
    end

    %% ---------- TARGETS ----------
    subgraph TGT["3 - Two targets, same horizon (5d)"]
        TR["RETURN leg<br/>target_next_5d_return<br/>(efficiency benchmark)"]
        TV["VOLATILITY leg - PRIMARY<br/>log target_fwd_vol_5d"]
    end

    %% ---------- FEATURE LADDER ----------
    subgraph LADDER["4 - Nested feature groups"]
        GA["A: price-only<br/>(return: naive | vol: HAR-RV)"]
        GB["B: + market"]
        GC["C: + COVID"]
        GD["D: + events + exposure"]
    end

    %% ---------- MODELS ----------
    subgraph MOD["5 - Models"]
        BENCH["Benchmarks<br/>return: naive-zero / mean<br/>vol: EWMA + GARCH(1,1)"]
        PRIM["Primary ML<br/>Lasso/Ridge, Random Forest, GBM"]
        ROB["NEURAL ROBUSTNESS LEG<br/>LSTM / GRU / Transformer<br/>(+ hybrids), multi-seed 42-46"]
    end

    %% ---------- EVAL ----------
    subgraph EVAL["6 - Forecast evaluation (nested, OOS)"]
        OOS["Out-of-sample R2 vs benchmark"]
        CW["Clark-West nested test<br/>HAC + cluster by date"]
        QL["Volatility: QLIKE + Mincer-Zarnowitz"]
        DIR["Return: directional acc + Pesaran-Timmermann"]
    end

    SENS["7 - Sensitivity / robustness grid<br/>(see section 2)"]
    OUT["8 - Results & narrative<br/>returns null + volatility signal<br/>+ event study co-headline"]

    DATA --> FEAT --> TGT --> LADDER --> MOD --> EVAL
    EVAL --> SENS --> OUT

    %% neural leg explicitly parallel + feeds sensitivity
    ROB -. same targets/splits/metrics .-> EVAL
    ROB ==> SENS

    classDef primary fill:#d8f0d8,stroke:#2a7,stroke-width:2px;
    classDef robust fill:#dde6ff,stroke:#46c,stroke-width:2px;
    classDef bench fill:#fff0d0,stroke:#d92,stroke-width:1px;
    class TV,PRIM primary;
    class ROB robust;
    class BENCH bench;
```

---

## 2. Sensitivity / robustness grid

Every primary finding (return null, volatility signal) is stress-tested along these axes. The **neural leg runs the same grid** so it doubles as the "is this a model-capacity artifact?" check.

```mermaid
flowchart LR
    CORE["Core result<br/>A vs C/D, both targets"]

    CORE --> S1["Horizon<br/>1 / 5 / 10 / 22 d"]
    CORE --> S2["Subperiod / regime<br/>2018-19 / 2020 / 2021 / 2022-23<br/>(2020-21 = in-shock = key)"]
    CORE --> S3["Exposure group<br/>vaccine-exposed vs comparison<br/>(built-in placebo)"]
    CORE --> S4["Lookback window<br/>10 / 20 / 40 / 50 / 60 d"]
    CORE --> S5["Model family<br/>benchmark / linear / tree / NEURAL"]
    CORE --> S6["Benchmark choice<br/>vol: EWMA vs GARCH vs HAR"]
    CORE --> S7["COVID feature lag<br/>t / t-1 / t-2 (reporting delay)"]
    CORE --> S8["Neural seeds<br/>42-46, report mean +/- sd"]

    S1 & S2 & S3 & S4 & S5 & S6 & S7 & S8 --> AGG["Aggregate via<br/>OOS-R2 + Clark-West<br/>per cell"]
    AGG --> VERDICT["Robustness verdict:<br/>does the signal survive?"]

    classDef key fill:#d8f0d8,stroke:#2a7,stroke-width:2px;
    classDef neural fill:#dde6ff,stroke:#46c,stroke-width:2px;
    class S2,S3 key;
    class S5,S8 neural;
```

---

## 3. Where the neural net fits (and why robustness, not headline)

```mermaid
flowchart TD
    Q{"Does a high-capacity<br/>sequence model change<br/>the conclusion?"}
    Q --> N["LSTM / GRU / Transformer<br/>30-day sequences, multi-seed"]
    N --> R1["If neural also fails to beat<br/>benchmark on RETURNS"]
    N --> R2["If neural confirms COVID gain<br/>on VOLATILITY"]
    R1 --> C1["=> return null is not a<br/>capacity artifact (strengthens H1)"]
    R2 --> C2["=> volatility signal is real<br/>across model classes (strengthens H2)"]
    C1 & C2 --> DONE["Neural leg = robustness evidence<br/>reported in one paragraph, not the contribution"]

    classDef neural fill:#dde6ff,stroke:#46c,stroke-width:2px;
    class N neural;
```

**Why this framing is the right use of the neural net:** the binding constraint in return prediction is information/efficiency, not model capacity — so a bigger model can only *confirm* the null, it cannot break it. On the volatility leg the neural net earns its keep differently: it shows the COVID gain is not an artifact of the linear/HAR functional form. Either way the conclusion is stronger *because* the neural net agrees, which is exactly what a robustness leg is for.

---

## 4. ASCII fallback (if Mermaid does not render)

```
DATA (daily OHLCV)            FEATURES                 TARGETS (5d horizon)
  pharma OHLCV  ----\                                   +------------------------+
  market ETFs   -----\---->  price / RV(GK) / market    |  RETURN  (benchmark)   |
  COVID severity ----/----->  COVID / event / exposure  |  VOLATILITY (PRIMARY)  |
  events/exposure --/                                    +-----------+------------+
                                                                     |
                              NESTED FEATURE GROUPS  A < B < C < D <--+
                                                                     |
        +------------------------------+-----------------------------+
        |                              |                             |
   BENCHMARKS                     PRIMARY ML                   NEURAL ROBUSTNESS
  naive / EWMA / GARCH / HAR   Lasso-Ridge / RF / GBM    LSTM / GRU / Transformer
        |                              |                     (multi-seed 42-46)
        +--------------+---------------+-------------+-------------+
                       v                                          v
              FORECAST EVALUATION (out-of-sample, nested)   (same metrics)
            OOS-R2 | Clark-West (HAC, cluster-by-date)
            vol: QLIKE + Mincer-Zarnowitz | ret: dir-acc + Pesaran-Timmermann
                       |
                       v
   SENSITIVITY GRID:  horizon x subperiod(2020-21!) x exposure(placebo)
                      x lookback x model-family x benchmark x COVID-lag x seed
                       |
                       v
   RESULTS:  returns NULL  +  volatility SIGNAL  +  event-study co-headline
```
