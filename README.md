# Is More Alternative Data Worth Its Computing Cost?

**AMS 560 / CSE 542, Fall 2026 · Group 13:** Ben Vilshansky, Mubashira Daoud, Dawood Khan, Talha Masood, Ryan Allison

This project measures whether adding more financial news to a stock-direction model buys enough predictive value to justify its computing cost. We predict next-day up/down moves for AAPL, NVDA, TSLA, AMD and AMZN (July 2020 – December 2023) from the FNSPID dataset. The same logistic-regression pipeline is fed 25%, 50%, 75% and 100% of 32,750 news headlines, scored by VADER (CPU) and FinBERT (GPU), while runtime, throughput and memory are measured.

**Main result.** Cost grows approximately linearly with the number of headlines (R² = 0.9995 for FinBERT), and FinBERT costs about 78× more per headline than VADER. No news model beat the price-only model at any data level. Price-only test ROC-AUC is 0.506, and FinBERT is 0.488, a difference of −0.018 with a 95% bootstrap interval of [−0.074, +0.035]. This is a **negative result** for our setup: logistic regression on daily average sentiment. Other model families may still extract value from news.

---

## 1. Repository & frozen version

| Item | Value |
| --- | --- |
| Repository | https://github.com/daoudm0/AMS560_Group13 |
| Frozen version for grading | tag **`v1.0-final`**, published as the GitHub release "Final submission" |
| Final report | `AMS560_Group13_Final_Report.pdf` (submitted on Brightspace) |
| Slides | `presentation/AMS_560_Group_13_Final_Presentation.pptx` |

The tag was created through GitHub's **Releases** page. The equivalent command-line steps are:

```bash
git tag -a v1.0-final -m "AMS 560 Group 13 final submission"
git push origin v1.0-final
```

Repository layout:

```
AMS560_Group13/
├── README.md
├── requirements.txt
├── deliverable1_data/
│   ├── AMS_560_Project.ipynb                      D1: builds group13_modeling_dataset.csv
│   └── Recreate_group13_modeling_dataset.ipynb    short rebuild of the same CSV
├── deliverable2_models/
│   ├── Financial_Only_Baseline.ipynb              D2: price-only model + always-up benchmark
│   ├── AMS_560_Financial_News_D2.ipynb            D2: news count, VADER, FinBERT models + bootstrap
│   ├── AMS_560_Project_alternative_data.ipynb     D2: exploratory VADER model (not used for final numbers)
│   ├── AMS560_Stronger_Baseline.ipynb             robustness: ten stronger price baselines
│   └── AMS560_News_Timing_Robustness.ipynb        robustness: 4 pm close-to-close news rule
├── deliverable3_4_scaling/
│   ├── AMS560_D3_D4_Scaling_Experiment.ipynb      D3 + D4: scaling experiment, cost model, tradeoff
│   └── AMS560_D3_D4_Scaling_Experiment.py         plain-Python export of the same notebook
├── results/
│   ├── d3_outputs/          our run of the scaling notebook (CSVs, figures, environment.json)
│   ├── timing_outputs/      our run of the news-timing notebook
│   └── stronger_baseline/   our run of the stronger-baseline notebook
├── original_team_notebooks/ notebooks as each member first wrote them (for ownership)
└── presentation/            final slides
```

---

## 2. Architecture & execution path

```
FNSPID on Hugging Face (prices + news parquet)
        │  DuckDB read_parquet with filter and column pushdown (5 tickers, needed columns)
        ▼
D1  group13_modeling_dataset.csv ── 4,560 company-days; models use 4,320 from 2020-07-13
        │                                   (stock-split glitch on 2020-07-06 removed)
        ├──► price features: daily return, 5-day return, volume
        │
        └──► 32,750 headlines ──► sentiment scoring (VADER on CPU, FinBERT on T4 GPU)
                                       │   timed: runtime, throughput, peak RAM, peak GPU memory
                                       ▼
                               score cache (headline_scores_full.csv, one score per headline)
                                       │
                                       ▼
D3                    nested subsets 25 / 50 / 75 / 100% × seeds 42, 1, 2, 3, 4
                                       │
                                       ▼
                    daily news features (log count, mean score, positive and negative share)
                                       │
                                       ▼
D2/D3   StandardScaler + LogisticRegression ── train 2020-07-13 → 2023-05-31 (3,635 rows)
                                               test  2023-06-01 → 2023-12-14 (685 rows, 137 days)
                                       │
                                       ▼
        metrics (ROC-AUC, accuracy, F1) + date-cluster bootstrap (2,000 resamples)
                                       │
                                       ▼
D4      tradeoff: linear cost fit, projection to 15.7M FNSPID records, marginal gain vs. cost
```

How each step works in the code:

- **Data (D1).** `AMS_560_Project.ipynb` queries `hf://datasets/beachside1234/FNSPID/...` directly with DuckDB. It keeps only the five tickers and needed columns, aggregates headlines to company-days, joins them to prices, and builds the next-day target per stock with `shift(-1)`. The news `Date` column is text ending in `UTC`, so date filters compare text. The last code cell ("GROUP 13 – DELIVERABLE 1 DATA PREPARATION") is all that is needed to build the CSV; earlier cells are exploration.
- **Models (D2).** Every model is `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))`, fitted on training dates only. VADER uses the compound score (labels at ±0.05). FinBERT uses `ProsusAI/finbert` (score = P(positive) − P(negative); batch 64, max 64 tokens).
- **Scaling (D3).** Key functions in `AMS560_D3_D4_Scaling_Experiment.ipynb`:
  - `nested_subsets(n, levels, seed)` makes one seeded permutation and cuts it at each level. It asserts that the subsets are nested and reproducible.
  - `vader_score` and `finbert_score` score the headlines.
  - `PeakRSS` samples RAM every 20 ms in a background thread. GPU memory comes from PyTorch's own peak counter.
  - `daily_news_features`, `model_frame` and `fit_and_score` build the features and fit and score the model for one subset.
- **Tradeoff (D4).** The same notebook fits runtime against headline count, writes `cost_projection.csv` and `marginal_analysis.csv`, and draws three figures.
- **Robustness.**
  - `AMS560_Stronger_Baseline.ipynb` (`make_model`, `evaluate`, `add_news`) ranks ten price baselines over six quarterly walk-forward folds, then adds news to the chosen one.
  - `AMS560_News_Timing_Robustness.ipynb` (`assign_utc_day`, `assign_close_to_close`) re-runs D2 with news after 4 pm New York time moved to the next trading day.

---

## 3. Environment & dependencies

| | Our run |
| --- | --- |
| Platform | Google Colab |
| GPU | Tesla T4 (used for FinBERT; recommended for speed) |
| CPU / RAM | 2 CPU threads, 13.6 GB RAM |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| Other packages | `duckdb`, `vaderSentiment`, `psutil`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `transformers` (Colab defaults on the run date) |

The hardware and the Python/PyTorch versions are recorded in `results/d3_outputs/environment.json`; other packages were Colab defaults on the run date. Each notebook installs what Colab lacks with `!pip -q install duckdb vaderSentiment psutil`. To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook
```

No API keys are needed. FNSPID is public on Hugging Face and is read over the network, so an internet connection is required.

---

## 4. Reproduction procedure

**Running a notebook in Colab**

1. Go to colab.research.google.com, then **File › Upload notebook**.
2. For GPU notebooks, choose **Runtime › Change runtime type › T4 GPU**.
3. Click **Connect** before uploading any input file. Drop input files into `/content/`, next to `sample_data`, not inside it.
4. Choose **Runtime › Run all**. Each notebook writes its outputs to a folder and downloads them as a `.zip`.

**Run order and expected numbers**

| # | Notebook | Hardware / time | Input to upload | Reproduces | Check that it prints |
| --- | --- | --- | --- | --- | --- |
| 1 | `deliverable1_data/AMS_560_Project.ipynb` | CPU, a few minutes | none | the dataset | `group13_modeling_dataset.csv` with **4,560** rows |
| 2 | `deliverable2_models/Financial_Only_Baseline.ipynb` | CPU, < 1 min | the CSV from step 1 | Report Table 1 (price-only and always-up rows) | price-only accuracy **0.530**, ROC-AUC **0.506**; always up **0.540** |
| 3 | `deliverable2_models/AMS_560_Financial_News_D2.ipynb` | T4, ~3 min | the CSV from step 1 | Report Table 1 (news rows) | FinBERT accuracy **0.515**, ROC-AUC **0.488** |
| 4 | `deliverable3_4_scaling/AMS560_D3_D4_Scaling_Experiment.ipynb` | T4 (FinBERT scoring took ≈ 4 min in total in the recorded run) | none (rebuilds the CSV if missing) | Report Tables 2–3, Figure 2, projection | the "100% level reproduces Deliverable 2" check is all `True`; FinBERT 100% runtime ≈ 95 s; R² ≈ 0.9995 |
| 5 | `deliverable2_models/AMS560_News_Timing_Robustness.ipynb` | T4, 5–10 min | none | Report §8.2 timing check, bootstrap interval | 99.6% midnight-UTC stamps; FinBERT − price-only ROC-AUC −0.018 [−0.074, +0.035] |
| 6 | `deliverable2_models/AMS560_Stronger_Baseline.ipynb` | CPU, ~3 min | `results/d3_outputs/headline_scores_full.csv` | Report §8.2 stronger baselines | "Loaded 32,750 per-headline scores"; chosen baseline ROC-AUC **0.500**; + FinBERT **0.490** |

**Where each report number comes from**

| Report item | File |
| --- | --- |
| Table 1 (model comparison) | `results/timing_outputs/timing_results.csv` (rows "UTC day (current)") |
| Bootstrap interval | `results/timing_outputs/timing_bootstrap.csv` |
| §8.2 stronger baselines | `results/stronger_baseline/validation_ranking.csv`, `news_on_stronger_baseline.csv`, `bootstrap.csv`, `summary.txt` |
| §8.2 timing check | `results/timing_outputs/summary.txt`, `reassignment_summary.csv` |
| Table 2 (cost by level) | `results/d3_outputs/systems_results.csv`, `fig1_runtime_throughput.png` |
| Figure 2 (ROC-AUC by level) | `results/d3_outputs/prediction_results_summary.csv`, `prediction_results_by_seed.csv`, `fig2_performance_vs_volume.png` |
| Table 3 (marginal analysis) | `results/d3_outputs/marginal_analysis.csv`, `fig3_tradeoff.png` |
| 13.7 GPU-hours / 11 minutes projection | `results/d3_outputs/cost_projection.csv` |
| 86% of news days at 25% | `results/d3_outputs/subset_coverage.csv` |
| All headline numbers in one place | `results/d3_outputs/summary.txt` |

**Fixed settings in every notebook**

- Sample starts 2020-07-13.
- Test period is 2023-06-01 to 2023-12-14.
- Scaling levels are 25/50/75/100%.
- Prediction seeds are 42, 1, 2, 3 and 4; the timing seed is 42.
- The bootstrap uses 2,000 date-cluster resamples (all five stocks of a test date resampled together) with seed 42.

Runtimes on a different GPU or Colab session will differ slightly. Prediction metrics should match the reported values to within the 0.006 consistency tolerance (FinBERT on a GPU is not fully deterministic).

---

## 5. Verification & ownership

**Verification built into the code**

- The D1 rebuild asserts **4,560** rows.
- `nested_subsets` asserts that each level contains the smaller one and that rebuilding with the same seed gives the same subsets.
- The scaling notebook checks that its 100% level reproduces the Deliverable 2 numbers within 0.006 in accuracy and ROC-AUC.
- `assign_close_to_close` asserts that no headline is moved to an earlier day.
- Saved outputs in `results/` let anyone check every report number without rerunning anything.

**Who did what**

| Component | Owner(s) | Where to verify |
| --- | --- | --- |
| D1 dataset preparation (DuckDB extraction, company selection, 4,560 company-days, stock-split fix) | Mubashira Daoud | `deliverable1_data/AMS_560_Project.ipynb`; `original_team_notebooks/AMS_560_Project D1 (Mubashira).ipynb` |
| D2 price-only baseline | Ryan Allison, Dawood Khan | `deliverable2_models/Financial_Only_Baseline.ipynb`; `original_team_notebooks/Financial_Only_Model_AMS_560_Project (Ryan, Dawood).ipynb` |
| D2 alternative-data models (VADER, FinBERT, bootstrap) | Talha Masood, Ben Vilshansky | `deliverable2_models/AMS_560_Financial_News_D2.ipynb`, `AMS_560_Project_alternative_data.ipynb`; `original_team_notebooks/AMS_560_Financial+News (Talha).ipynb`, `AMS_560_Project_alternative_data (Ben).ipynb` |
| D2 robustness checks (ten stronger baselines; 4 pm news timing) | Mubashira Daoud | `deliverable2_models/AMS560_Stronger_Baseline.ipynb`, `AMS560_News_Timing_Robustness.ipynb`; `results/stronger_baseline/`, `results/timing_outputs/` |
| D3 scaling experiment | 25%: Mubashira Daoud and Ben Vilshansky · 50%: Ryan Allison · 75%: Dawood Khan · 100%: Talha Masood | `deliverable3_4_scaling/`; `results/d3_outputs/` |
| D4 tradeoff analysis, final report, presentation | All members | cost-model and figure cells of the scaling notebook; report PDF; `presentation/` |

Notes:

- The notebooks in `deliverable*/` are cleaned versions used for the final numbers: comments were corrected and shared settings were aligned. `original_team_notebooks/` keeps each member's first version.
- Ben's original alternative-data notebook opens with an early dataset-preparation section that used a different company list (with MSFT and GOOGL). The final dataset is the D1 one above.
