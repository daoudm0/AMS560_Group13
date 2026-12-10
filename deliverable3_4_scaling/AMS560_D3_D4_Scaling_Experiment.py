# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Deliverables 3 & 4: Alternative-Data Scaling Experiment and Tradeoff Analysis
#
# **Research question.** As more alternative data (news headlines) goes into the pipeline, does predictive value keep improving, level off, or never show up at all, while the computing cost keeps rising?
#
# **What stays fixed (same as the Financial + News notebook, Deliverable 2):**
#
# | Item | Setting |
# | --- | --- |
# | Dataset | `group13_modeling_dataset.csv`, sample starts 2020-07-13 (stock-split fix) |
# | Target | `next_day_direction` |
# | Financial features | `daily_return`, `5_day_return`, `volume` |
# | News features | `log_news_count`, `sent_mean`, `sent_pos_share`, `sent_neg_share` |
# | Model | StandardScaler + LogisticRegression(`max_iter=1000`, `random_state=42`) |
# | Split | train before 2023-06-01, test 2023-06-01 to 2023-12-14 |
# | Sentiment settings | VADER (cutoffs ±0.05); FinBERT `ProsusAI/finbert`, batch 64, max 64 tokens |
#
# **What changes:** only the share of headlines entering the pipeline: 0%, 25%, 50%, 75% and 100%.
#
# **How the subsets are built.** We shuffle the headline list once with a fixed seed and take the first 25%, 50%, 75% or 100%. This makes the subsets **nested** (every headline in the 25% set is also in the 50% set, and so on) and **reproducible**. The company-day rows and the test dates never change. Only the news features on those rows are computed from fewer or more headlines. The 0% level is the financial-only model.
#
# **What we measure at each level:**
# - Systems: number of headlines and tokens, sentiment runtime, throughput (headlines/s and tokens/s), peak process memory (RAM), peak GPU memory, and the time for the downstream steps (daily aggregation, model training).
# - Prediction: accuracy, precision, recall, F1 and ROC-AUC on the fixed test period.
#
# **Run on Colab with a GPU** (Runtime → Change runtime type → T4 GPU) so the FinBERT timings are comparable with Deliverable 2. Upload `group13_modeling_dataset.csv` to `/content/` first. The full run takes roughly 10–15 minutes on a T4.

# %% [markdown]
# ## 0. Setup

# %%
# !pip -q install duckdb vaderSentiment psutil

# %%
import os
import gc
import time
import json
import platform
import threading

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
import psutil

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ---- same settings as the Financial + News notebook (Deliverable 2) ----
DATA_PATH = "/content/group13_modeling_dataset.csv"
RAW_NEWS_PATH = "hf://datasets/beachside1234/FNSPID/Stock_news/nasdaq_exteral_data.parquet"
TICKERS = ("AAPL", "NVDA", "TSLA", "AMD", "AMZN")
SAMPLE_START = "2020-07-13"
SPLIT_DATE = pd.Timestamp("2023-06-01")
TARGET = "next_day_direction"
FINANCIAL_FEATURES = ["daily_return", "5_day_return", "volume"]

FINBERT_NAME = "ProsusAI/finbert"
FINBERT_BATCH_SIZE = 64
FINBERT_MAX_LEN = 64

# ---- scaling-experiment settings (Deliverable 3) ----
SCALE_LEVELS = [0.25, 0.50, 0.75, 1.00]   # share of headlines entering the pipeline
SYSTEMS_SEED = 42                          # seed for the subsets used in the timing runs
PRED_SEEDS = [42, 1, 2, 3, 4]              # seeds for the prediction runs (different random subsets)
VADER_REPEATS = 3                          # timing repeats; we report the median
FINBERT_REPEATS = 1                        # set to 2-3 if you have time; median is reported

# Optional extra: cost of scoring full article text instead of headlines
RUN_ARTICLE_COST = True
ARTICLE_SAMPLE_SIZE = 500

# Size of the whole FNSPID news collection (Dong et al., 2024), used for the cost projection
FNSPID_TOTAL_NEWS = 15_700_000

OUT_DIR = "/content/d3_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# %% [markdown]
# ### Record the hardware
#
# Runtime numbers only mean something next to the hardware they were measured on, so we save it with the results.

# %%
import torch

env = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu": platform.processor() or platform.machine(),
    "cpu_cores_logical": psutil.cpu_count(logical=True),
    "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
    "finbert_batch_size": FINBERT_BATCH_SIZE,
    "finbert_max_len": FINBERT_MAX_LEN,
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    print("WARNING: no GPU found. FinBERT will be slow and timings won't match Deliverable 2.")
for k, v in env.items():
    print(f"{k:20s} {v}")
with open(f"{OUT_DIR}/environment.json", "w") as f:
    json.dump(env, f, indent=2)

# %% [markdown]
# ### Peak-memory helper
#
# `PeakRSS` checks the process memory (RAM) every 20 ms in a background thread and keeps the highest value. On the GPU we use PyTorch's own peak counter.

# %%
class PeakRSS:
    """Context manager that records the peak resident memory (MB) of this process."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())

    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.start = self.proc.memory_info().rss
        self.peak = self.start
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._watch, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.peak_mb = self.peak / 1e6
        self.delta_mb = (self.peak - self.start) / 1e6

# %% [markdown]
# ## 1. Load the modeling data (same as Deliverable 2)
#
# If `group13_modeling_dataset.csv` isn't in `/content/`, the next cell rebuilds it from FNSPID with the same code as the Deliverable 1 notebook (its final "data preparation" cell). It keeps only the columns this notebook needs, so it skips the large article-text columns. It takes a few minutes. If you already have the CSV, upload it and this step is skipped.

# %%
if not os.path.exists(DATA_PATH):
    print("Dataset not found - rebuilding it from FNSPID (same steps as Deliverable 1)...")
    ticker_files = {"AAPL": "AAPL.parquet", "NVDA": "nvda.parquet", "TSLA": "TSLA.parquet",
                    "AMD": "AMD.parquet", "AMZN": "AMZN.parquet"}
    frames = []
    for ticker, filename in ticker_files.items():
        frames.append(duckdb.sql(f"""
            SELECT date, "adj close", volume, '{ticker}' AS Stock_symbol
            FROM read_parquet('hf://datasets/beachside1234/FNSPID/Stock_price/full_history/{filename}')
            WHERE date >= '2020-04-27' AND date <= '2023-12-16'
        """).df())
    stock_data = pd.concat(frames, ignore_index=True)
    stock_data = stock_data.sort_values(["Stock_symbol", "date"]).reset_index(drop=True)
    g = stock_data.groupby("Stock_symbol")["adj close"]
    stock_data["daily_return"] = g.pct_change()
    stock_data["5_day_return"] = g.pct_change(periods=5)
    stock_data["next_day_adj_close"] = g.shift(-1)
    stock_data["next_day_direction"] = (stock_data["next_day_adj_close"] > stock_data["adj close"]).astype(int)
    stock_data["date_only"] = pd.to_datetime(stock_data["date"]).dt.date

    news_counts = duckdb.sql(f"""
        SELECT Date, Stock_symbol
        FROM read_parquet('{RAW_NEWS_PATH}')
        WHERE Stock_symbol IN {TICKERS}
          AND Date >= '2020-04-27' AND Date <= '2023-12-16 23:59:59'
    """).df()
    news_counts["date_only"] = pd.to_datetime(news_counts["Date"], utc=True).dt.date
    news_counts = news_counts.groupby(["date_only", "Stock_symbol"]).size().reset_index(name="news_count")

    built = stock_data.merge(news_counts, on=["date_only", "Stock_symbol"], how="left")
    built["news_count"] = built["news_count"].fillna(0)
    built = built[built["next_day_adj_close"].notna()].dropna(subset=["daily_return", "5_day_return"])
    built.to_csv(DATA_PATH, index=False)
    print("Rebuilt dataset:", built.shape, "(Deliverable 1 had 4,560 rows)")
    assert len(built) == 4560, "Row count differs from Deliverable 1 - check before continuing."

# %%
df = pd.read_csv(DATA_PATH)
df["date_only"] = pd.to_datetime(df["date_only"])
df = df[df["date_only"] >= SAMPLE_START].copy()
df = df.sort_values(["Stock_symbol", "date_only"]).reset_index(drop=True)

train_mask = (df["date_only"] < SPLIT_DATE).to_numpy()
test_mask = ~train_mask
print("Company-day rows:", len(df))
print("Train rows:", train_mask.sum(), "| Test rows:", test_mask.sum())
print("Test period:", df.loc[test_mask, "date_only"].min().date(), "to", df.loc[test_mask, "date_only"].max().date())

# %% [markdown]
# ## 2. Load the individual headlines
#
# Same DuckDB query as Deliverable 2. We time the download because loading data is part of the pipeline cost.

# %%
news_query = f"""
SELECT Date, Stock_symbol, Article_title
FROM read_parquet('{RAW_NEWS_PATH}')
WHERE Stock_symbol IN {TICKERS}
  AND Date >= '2020-04-27'
  AND Date <= '2023-12-16 23:59:59'
"""

t0 = time.perf_counter()
headlines_raw = duckdb.sql(news_query).df()
ingest_seconds = time.perf_counter() - t0

headlines_raw["Date"] = pd.to_datetime(headlines_raw["Date"], utc=True)
headlines_raw["date_only"] = pd.to_datetime(headlines_raw["Date"].dt.date)
headlines_raw["Article_title"] = headlines_raw["Article_title"].fillna("").astype(str).str.strip()
print(f"Loaded {len(headlines_raw):,} headlines in {ingest_seconds:.1f}s")

# %% [markdown]
# ### Define the headline universe
#
# Only headlines that land on a company-day in the modeling data can affect the model. Headlines from weekends, holidays or before 2020-07-13 are dropped during the merge, so they are not part of the experiment. The **universe** is the headlines that match a modeling row, and the 25/50/75/100% levels are shares of this universe.
#
# We also sort the headlines in a fixed order. DuckDB does not promise the same row order on every run, and the random subsets depend on the order.

# %%
model_keys = df[["date_only", "Stock_symbol"]].drop_duplicates()
headlines = headlines_raw.merge(model_keys, on=["date_only", "Stock_symbol"], how="inner")
headlines = headlines.sort_values(
    ["date_only", "Stock_symbol", "Date", "Article_title"], kind="mergesort"
).reset_index(drop=True)

N_HEADLINES = len(headlines)
texts = headlines["Article_title"].tolist()
print(f"Headlines loaded: {len(headlines_raw):,}")
print(f"Headlines in the universe (match a modeling row): {N_HEADLINES:,}")

# Check: counts per company-day should equal news_count in the dataset
recount = headlines.groupby(["date_only", "Stock_symbol"]).size().rename("recount").reset_index()
check = df.merge(recount, on=["date_only", "Stock_symbol"], how="left")
check["recount"] = check["recount"].fillna(0)
match_rate = (check["recount"] == check["news_count"]).mean()
print(f"Rows where the recount matches news_count: {match_rate:.1%}")
assert match_rate > 0.99, "Headline counts don't match the dataset; check the date filter."

# %% [markdown]
# ## 3. Build the nested subsets
#
# One random shuffle per seed, then take the first k% of it. Because every level is a prefix of the same shuffle, the levels are nested automatically.

# %%
def nested_subsets(n, levels, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return {lvl: np.sort(perm[: int(round(lvl * n))]) for lvl in levels}


subsets_by_seed = {s: nested_subsets(N_HEADLINES, SCALE_LEVELS, s) for s in PRED_SEEDS}
systems_subsets = nested_subsets(N_HEADLINES, SCALE_LEVELS, SYSTEMS_SEED)

# Checks: correct sizes, nested, and the same every time we rebuild them
for s, subs in subsets_by_seed.items():
    for a, b in zip(SCALE_LEVELS[:-1], SCALE_LEVELS[1:]):
        assert set(subs[a]).issubset(subs[b]), f"seed {s}: {a} not inside {b}"
    assert len(subs[1.0]) == N_HEADLINES
assert all(np.array_equal(systems_subsets[l], nested_subsets(N_HEADLINES, SCALE_LEVELS, SYSTEMS_SEED)[l])
           for l in SCALE_LEVELS)
print("Subsets are nested and reproducible.")

# How much of the data each level covers (seed 42)
rows = []
n_rows_with_news_full = (df["news_count"] > 0).sum()
for lvl in SCALE_LEVELS:
    sub = headlines.iloc[systems_subsets[lvl]]
    days_with_news = sub.groupby(["date_only", "Stock_symbol"]).ngroups
    rows.append({
        "level": lvl,
        "headlines": len(sub),
        "company_days_with_news": days_with_news,
        "share_of_news_days_covered": days_with_news / n_rows_with_news_full,
        **{f"n_{t}": (sub["Stock_symbol"] == t).sum() for t in TICKERS},
    })
coverage = pd.DataFrame(rows)
coverage.to_csv(f"{OUT_DIR}/subset_coverage.csv", index=False)
coverage.round(3)

# %% [markdown]
# Note: going from 25% to 100% of the headlines does **not** add the same share of new company-days with news. Many days have several headlines, so even 25% of the headlines already reaches a large share of the news days. More headlines mostly make each day's sentiment average more precise and raise the counts.

# %% [markdown]
# ## 4. Systems benchmark: sentiment scoring cost at each level
#
# For each level we score the subset from scratch and record the runtime. VADER is repeated `VADER_REPEATS` times and we report the median. For FinBERT, the model is loaded once (load time is recorded separately) and warmed up on a small batch, so one-time GPU start-up costs don't land on the 25% level.

# %%
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()


def vader_score(batch_texts):
    scores = np.array([vader.polarity_scores(t)["compound"] if t else 0.0 for t in batch_texts])
    labels = np.where(scores > 0.05, "positive", np.where(scores < -0.05, "negative", "neutral"))
    return scores, labels

# %%
from transformers import AutoTokenizer, AutoModelForSequenceClassification

t0 = time.perf_counter()
fb_tok = AutoTokenizer.from_pretrained(FINBERT_NAME)
fb_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_NAME).to(DEVICE).eval()
finbert_load_seconds = time.perf_counter() - t0

id2label = {i: l.lower() for i, l in fb_model.config.id2label.items()}
POS_ID = [i for i, l in id2label.items() if l == "positive"][0]
NEG_ID = [i for i, l in id2label.items() if l == "negative"][0]


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def finbert_score(batch_texts, batch_size=FINBERT_BATCH_SIZE, max_len=FINBERT_MAX_LEN):
    """Same scoring as Deliverable 2: score = P(positive) - P(negative), label = most likely class."""
    all_probs, n_tokens = [], 0
    with torch.no_grad():
        for i in range(0, len(batch_texts), batch_size):
            batch = [t if t else "." for t in batch_texts[i:i + batch_size]]
            enc = fb_tok(batch, padding=True, truncation=True,
                         max_length=max_len, return_tensors="pt").to(DEVICE)
            n_tokens += int(enc["attention_mask"].sum())
            probs = torch.softmax(fb_model(**enc).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    _sync()
    probs = np.vstack(all_probs)
    scores = probs[:, POS_ID] - probs[:, NEG_ID]
    labels = np.array([id2label[k] for k in probs.argmax(axis=1)])
    empty = np.array([not t for t in batch_texts])
    scores[empty] = 0.0
    labels[empty] = "neutral"
    return scores, labels, n_tokens


# warm-up (not timed)
_ = finbert_score(texts[:256])
print(f"FinBERT loaded in {finbert_load_seconds:.1f}s on {DEVICE}")

# %%
systems_rows = []
full_scores = {}   # per-headline scores from the 100% run, reused in section 5

for lvl in SCALE_LEVELS:
    idx = systems_subsets[lvl]
    lvl_texts = [texts[i] for i in idx]
    n_vader_tokens = sum(len(t.split()) for t in lvl_texts)

    # ---- VADER ----
    times = []
    for r in range(VADER_REPEATS):
        gc.collect()
        with PeakRSS() as mem:
            t0 = time.perf_counter()
            v_scores, v_labels = vader_score(lvl_texts)
            times.append(time.perf_counter() - t0)
    systems_rows.append({
        "method": "VADER", "level": lvl, "headlines": len(idx), "tokens": n_vader_tokens,
        "runtime_s": float(np.median(times)), "runtime_min_s": min(times), "runtime_max_s": max(times),
        "peak_rss_mb": mem.peak_mb, "rss_increase_mb": mem.delta_mb, "peak_gpu_mb": np.nan,
    })

    # ---- FinBERT ----
    times = []
    for r in range(FINBERT_REPEATS):
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with PeakRSS() as mem:
            t0 = time.perf_counter()
            f_scores, f_labels, n_fb_tokens = finbert_score(lvl_texts)
            times.append(time.perf_counter() - t0)
    systems_rows.append({
        "method": "FinBERT", "level": lvl, "headlines": len(idx), "tokens": n_fb_tokens,
        "runtime_s": float(np.median(times)), "runtime_min_s": min(times), "runtime_max_s": max(times),
        "peak_rss_mb": mem.peak_mb, "rss_increase_mb": mem.delta_mb,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else np.nan,
    })

    if lvl == 1.0:
        full_scores["vader"] = (v_scores, v_labels)
        full_scores["finbert"] = (f_scores, f_labels)

    print(f"{lvl:>4.0%}: {len(idx):>6,} headlines | VADER {systems_rows[-2]['runtime_s']:6.2f}s"
          f" | FinBERT {systems_rows[-1]['runtime_s']:6.2f}s")

systems = pd.DataFrame(systems_rows)
systems["headlines_per_s"] = systems["headlines"] / systems["runtime_s"]
systems["tokens_per_s"] = systems["tokens"] / systems["runtime_s"]
systems["ms_per_headline"] = 1000 * systems["runtime_s"] / systems["headlines"]

# Save per-headline scores so the prediction part can be rerun without FinBERT
pd.DataFrame({
    "date_only": headlines["date_only"], "Stock_symbol": headlines["Stock_symbol"],
    "vader_score": full_scores["vader"][0], "vader_label": full_scores["vader"][1],
    "finbert_score": full_scores["finbert"][0], "finbert_label": full_scores["finbert"][1],
}).to_csv(f"{OUT_DIR}/headline_scores_full.csv", index=False)

systems.round(3)

# %% [markdown]
# Note on tokens: for FinBERT, `tokens` counts the word-piece tokens the model actually processed (padding not included). For VADER, it counts whitespace-separated words. The two are close but not identical, so compare tokens/s within a method, not across methods.

# %% [markdown]
# ## 5. Prediction at each level
#
# For each level and each seed, we rebuild the daily news features **using only the headlines in that subset** and then retrain the same logistic regression.
#
# **Why we reuse the 100% scores here.** A headline's sentiment score does not depend on which other headlines are in the subset, so scoring the 25% subset gives the same per-headline numbers as looking them up in the 100% run. Reusing the scores lets us repeat the prediction with five different random subsets without running FinBERT 20 more times. Runtimes come only from section 4, where each level really was scored from scratch.
#
# We also time the downstream steps (daily aggregation and model training) at each level so they can be compared with the sentiment cost.

# %%
def daily_news_features(idx, scores, labels):
    tmp = headlines.iloc[idx][["date_only", "Stock_symbol"]].copy()
    tmp["score"] = scores[idx]
    tmp["pos"] = (labels[idx] == "positive").astype(float)
    tmp["neg"] = (labels[idx] == "negative").astype(float)
    return tmp.groupby(["date_only", "Stock_symbol"]).agg(
        sub_news_count=("score", "size"),
        sent_mean=("score", "mean"),
        sent_pos_share=("pos", "mean"),
        sent_neg_share=("neg", "mean"),
    ).reset_index()


def model_frame(idx, scores, labels):
    """Modeling rows plus news features built only from the headlines in idx."""
    out = df[["date_only", "Stock_symbol", TARGET] + FINANCIAL_FEATURES].merge(
        daily_news_features(idx, scores, labels), on=["date_only", "Stock_symbol"], how="left"
    )
    news_cols = ["sub_news_count", "sent_mean", "sent_pos_share", "sent_neg_share"]
    out[news_cols] = out[news_cols].fillna(0.0)
    out["log_news_count"] = np.log1p(out["sub_news_count"])
    return out


def fit_and_score(frame, features):
    tr = frame[train_mask]
    te = frame[test_mask]
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    t0 = time.perf_counter()
    m.fit(tr[features], tr[TARGET])
    train_s = time.perf_counter() - t0
    pred = m.predict(te[features])
    prob = m.predict_proba(te[features])[:, 1]
    y = te[TARGET]
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob),
        "frac_pred_up": pred.mean(),
        "train_s": train_s,
    }


NEWS_FEATURES = ["log_news_count", "sent_mean", "sent_pos_share", "sent_neg_share"]
FEATURE_SETS = {
    "News count only": FINANCIAL_FEATURES + ["log_news_count"],
    "VADER": FINANCIAL_FEATURES + NEWS_FEATURES,
    "FinBERT": FINANCIAL_FEATURES + NEWS_FEATURES,
}
SCORE_SOURCE = {"News count only": "vader", "VADER": "vader", "FinBERT": "finbert"}

# %%
pred_rows = []

# 0% level = financial-only model (same for every seed)
fin_only = fit_and_score(model_frame(np.array([], dtype=int), *full_scores["vader"]), FINANCIAL_FEATURES)
for method in FEATURE_SETS:
    for s in PRED_SEEDS:
        pred_rows.append({"method": method, "level": 0.0, "seed": s, "headlines": 0,
                          "aggregate_s": 0.0, **fin_only})

for method, feats in FEATURE_SETS.items():
    scores, labels = full_scores[SCORE_SOURCE[method]]
    for s in PRED_SEEDS:
        for lvl in SCALE_LEVELS:
            idx = subsets_by_seed[s][lvl]
            t0 = time.perf_counter()
            frame = model_frame(idx, scores, labels)
            agg_s = time.perf_counter() - t0
            pred_rows.append({"method": method, "level": lvl, "seed": s, "headlines": len(idx),
                              "aggregate_s": agg_s, **fit_and_score(frame, feats)})

pred = pd.DataFrame(pred_rows)
pred.to_csv(f"{OUT_DIR}/prediction_results_by_seed.csv", index=False)

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "frac_pred_up"]
pred_summary = (
    pred.groupby(["method", "level"])[METRICS + ["headlines", "aggregate_s", "train_s"]]
    .agg(["mean", "std"])
)
pred_summary.columns = [f"{a}_{b}" for a, b in pred_summary.columns]
pred_summary = pred_summary.reset_index()
pred_summary.to_csv(f"{OUT_DIR}/prediction_results_summary.csv", index=False)

pred_summary[["method", "level", "headlines_mean", "Accuracy_mean", "Accuracy_std",
              "F1_mean", "ROC-AUC_mean", "ROC-AUC_std", "frac_pred_up_mean"]].round(3)

# %% [markdown]
# ### Check: the 100% level should reproduce Deliverable 2
#
# At 100%, the features are exactly the Deliverable 2 features, so the metrics should match the Deliverable 2 table. FinBERT can differ in the third decimal because GPU arithmetic is not perfectly deterministic.

# %%
d2_reference = pd.DataFrame({
    "method": ["Financial only", "News count only", "VADER", "FinBERT"],
    "D2 Accuracy": [0.530, 0.511, 0.479, 0.515],
    "D2 ROC-AUC": [0.506, 0.498, 0.472, 0.488],
})
now = [("Financial only", fin_only["Accuracy"], fin_only["ROC-AUC"])]
for m in FEATURE_SETS:
    r = pred_summary[(pred_summary["method"] == m) & (pred_summary["level"] == 1.0)].iloc[0]
    now.append((m, r["Accuracy_mean"], r["ROC-AUC_mean"]))
d2_check = d2_reference.merge(pd.DataFrame(now, columns=["method", "D3 Accuracy", "D3 ROC-AUC"]), on="method")
d2_check["match"] = ((d2_check["D2 Accuracy"] - d2_check["D3 Accuracy"]).abs() < 0.006) & \
                    ((d2_check["D2 ROC-AUC"] - d2_check["D3 ROC-AUC"]).abs() < 0.006)
d2_check.round(3)

# %% [markdown]
# ## 6. Downstream pipeline cost
#
# The total pipeline at each level is: load headlines → score sentiment → aggregate to company-days → train the model. Loading happens once for the whole universe, so we spread it evenly over the headlines (an approximation). Aggregation and training times are the medians from section 5.

# %%
downstream = (
    pred[pred["level"] > 0].groupby("level")[["aggregate_s", "train_s"]].median().reset_index()
)
pipeline = systems.merge(downstream, on="level")
pipeline["ingest_s"] = ingest_seconds * pipeline["headlines"] / N_HEADLINES
pipeline["total_s"] = pipeline[["ingest_s", "runtime_s", "aggregate_s", "train_s"]].sum(axis=1)
pipeline["sentiment_share_of_total"] = pipeline["runtime_s"] / pipeline["total_s"]
pipeline.to_csv(f"{OUT_DIR}/systems_results.csv", index=False)
pipeline[["method", "level", "headlines", "ingest_s", "runtime_s", "aggregate_s", "train_s",
          "total_s", "sentiment_share_of_total", "headlines_per_s", "peak_rss_mb", "peak_gpu_mb"]].round(3)

# %% [markdown]
# # Deliverable 4: Predictive value vs. computational cost

# %% [markdown]
# ## 7. How does cost grow with data volume?
#
# We fit a straight line, runtime = fixed cost + cost per headline × headlines, for each method. If the line fits well (R² near 1), cost grows linearly, and the slope is the marginal cost of one more headline.

# %%
cost_models = {}
for method, g in systems.groupby("method"):
    slope, intercept = np.polyfit(g["headlines"], g["runtime_s"], 1)
    fitted = intercept + slope * g["headlines"]
    ss_res = ((g["runtime_s"] - fitted) ** 2).sum()
    ss_tot = ((g["runtime_s"] - g["runtime_s"].mean()) ** 2).sum()
    cost_models[method] = {"intercept_s": intercept, "s_per_headline": slope,
                           "ms_per_headline": 1000 * slope,
                           "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan}
cost_models = pd.DataFrame(cost_models).T
cost_models["FinBERT / VADER cost ratio"] = cost_models["s_per_headline"] / cost_models.loc["VADER", "s_per_headline"]
cost_models.round(5)

# %% [markdown]
# ### Projection to larger data volumes
#
# Using the per-headline cost above, we estimate how long sentiment scoring would take at bigger scales on the same hardware. These are linear extrapolations, so treat them as order-of-magnitude estimates.

# %%
projection_sizes = {
    "This study (universe)": N_HEADLINES,
    "10x this study": 10 * N_HEADLINES,
    "All FNSPID news (15.7M)": FNSPID_TOTAL_NEWS,
}
proj = []
for label, n in projection_sizes.items():
    row = {"scenario": label, "headlines": n}
    for method in cost_models.index:
        sec = cost_models.loc[method, "intercept_s"] + cost_models.loc[method, "s_per_headline"] * n
        row[f"{method} hours"] = sec / 3600
    proj.append(row)
projection = pd.DataFrame(proj)
projection.to_csv(f"{OUT_DIR}/cost_projection.csv", index=False)
projection.round(3)

# %% [markdown]
# ## 8. Marginal analysis: what does each extra 25% buy?
#
# For each step (0→25%, 25→50%, ...) we compare the extra sentiment compute time with the change in ROC-AUC and accuracy (mean over seeds). Because ROC-AUC differences of a few points are within noise for this test set (see the bootstrap in Deliverable 2), we also show the seed-to-seed standard deviation.

# %%
marg_rows = []
for method in ["VADER", "FinBERT"]:
    ps = pred_summary[pred_summary["method"] == method].set_index("level")
    sy = systems[systems["method"] == method].set_index("level")
    levels = [0.0] + SCALE_LEVELS
    for a, b in zip(levels[:-1], levels[1:]):
        cost_a = 0.0 if a == 0 else sy.loc[a, "runtime_s"]
        cost_b = sy.loc[b, "runtime_s"]
        marg_rows.append({
            "method": method, "step": f"{a:.0%} → {b:.0%}",
            "extra_headlines": int(ps.loc[b, "headlines_mean"] - ps.loc[a, "headlines_mean"]),
            "extra_compute_s": cost_b - cost_a,
            "delta_ROC-AUC": ps.loc[b, "ROC-AUC_mean"] - ps.loc[a, "ROC-AUC_mean"],
            "delta_Accuracy": ps.loc[b, "Accuracy_mean"] - ps.loc[a, "Accuracy_mean"],
            "ROC-AUC_std_at_new_level": ps.loc[b, "ROC-AUC_std"],
        })
marginal = pd.DataFrame(marg_rows)
marginal["delta_ROC-AUC_per_compute_min"] = marginal["delta_ROC-AUC"] / (marginal["extra_compute_s"] / 60)
marginal.to_csv(f"{OUT_DIR}/marginal_analysis.csv", index=False)
marginal.round(4)

# %% [markdown]
# ## 9. Figures for the report

# %%
COLORS = {"VADER": "#2a78b5", "FinBERT": "#d1572b", "News count only": "#6b7a8f"}
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: runtime and throughput vs data volume
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for method, g in systems.groupby("method"):
    axes[0].plot(g["headlines"], g["runtime_s"], "o-", color=COLORS[method], label=method)
    axes[1].plot(g["headlines"], g["headlines_per_s"], "o-", color=COLORS[method], label=method)
axes[0].set_yscale("log")
axes[0].set_xlabel("Headlines processed")
axes[0].set_ylabel("Sentiment runtime (s, log scale)")
axes[0].set_title("Runtime grows with data volume")
axes[1].set_yscale("log")
axes[1].set_xlabel("Headlines processed")
axes[1].set_ylabel("Throughput (headlines/s, log scale)")
axes[1].set_title("Throughput stays roughly constant")
for ax in axes:
    ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig1_runtime_throughput.png", bbox_inches="tight")
plt.show()

# %%
# Figure 2: predictive performance vs data volume
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
always_up_acc = df.loc[test_mask, TARGET].mean()
for ax, metric in zip(axes, ["ROC-AUC", "Accuracy"]):
    for method in FEATURE_SETS:
        g = pred_summary[pred_summary["method"] == method]
        ax.errorbar(100 * g["level"], g[f"{metric}_mean"], yerr=g[f"{metric}_std"],
                    fmt="o-", capsize=3, color=COLORS[method], label=method)
    ax.axhline(fin_only[metric], color="black", lw=1, ls="--", label="Financial only")
    if metric == "ROC-AUC":
        ax.axhline(0.5, color="grey", lw=1, ls=":", label="Random (0.5)")
    else:
        ax.axhline(always_up_acc, color="grey", lw=1, ls=":", label=f"Always up ({always_up_acc:.3f})")
    ax.set_xlabel("Share of headlines used (%)")
    ax.set_ylabel(f"Test {metric}")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(f"{metric} vs. amount of news data")
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig2_performance_vs_volume.png", bbox_inches="tight")
plt.show()

# %%
# Figure 3: the tradeoff — change in ROC-AUC vs compute spent
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for method in ["VADER", "FinBERT"]:
    sy = systems[systems["method"] == method].set_index("level")
    ps = pred_summary[pred_summary["method"] == method].set_index("level")
    x = [sy.loc[l, "runtime_s"] for l in SCALE_LEVELS]
    y = [ps.loc[l, "ROC-AUC_mean"] - fin_only["ROC-AUC"] for l in SCALE_LEVELS]
    e = [ps.loc[l, "ROC-AUC_std"] for l in SCALE_LEVELS]
    ax.errorbar(x, y, yerr=e, fmt="o-", capsize=3, color=COLORS[method], label=method)
    for xi, yi, l in zip(x, y, SCALE_LEVELS):
        ax.annotate(f"{l:.0%}", (xi, yi), textcoords="offset points", xytext=(4, 5), fontsize=8)
ax.axhline(0, color="black", lw=1, ls="--", label="Financial only (0% news)")
ax.set_xscale("log")
ax.set_xlabel("Sentiment compute time (s, log scale)")
ax.set_ylabel("ROC-AUC change vs. financial only")
ax.set_title("Predictive gain vs. computational cost")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_tradeoff.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. (Optional) Cost of scoring full articles instead of headlines
#
# The Deliverable 1 notebook planned full article text as a possible extension. Here we measure, on a random sample of articles, how much more each document costs to score than a headline. FinBERT can only read 512 tokens, so long articles are cut off. We report how often that happens, since it is a real limit of the method.

# %%
if RUN_ARTICLE_COST:
    art_query = f"""
    SELECT Article
    FROM read_parquet('{RAW_NEWS_PATH}')
    WHERE Stock_symbol IN {TICKERS}
      AND Date >= '2020-07-13'
      AND Date <= '2023-12-16 23:59:59'
      AND Article IS NOT NULL
    """
    articles = duckdb.sql(art_query).df()["Article"].astype(str)
    articles = articles.sample(n=min(ARTICLE_SAMPLE_SIZE, len(articles)), random_state=SYSTEMS_SEED).tolist()
    n_articles_total = int(duckdb.sql(
        art_query.replace("SELECT Article", "SELECT COUNT(*) AS n")).df()["n"].iloc[0])

    full_tok_lens = [len(fb_tok(a, truncation=False)["input_ids"]) for a in articles]
    truncated_share = np.mean([n > 512 for n in full_tok_lens])

    t0 = time.perf_counter()
    _ = vader_score(articles)
    vader_art_s = time.perf_counter() - t0

    _sync()
    t0 = time.perf_counter()
    _ = finbert_score(articles, batch_size=16, max_len=512)
    finbert_art_s = time.perf_counter() - t0

    head_cost = systems[systems["level"] == 1.0].set_index("method")["ms_per_headline"]
    article_cost = pd.DataFrame({
        "method": ["VADER", "FinBERT"],
        "ms_per_article": [1000 * vader_art_s / len(articles), 1000 * finbert_art_s / len(articles)],
    })
    article_cost["ms_per_headline"] = article_cost["method"].map(head_cost)
    article_cost["article / headline cost"] = article_cost["ms_per_article"] / article_cost["ms_per_headline"]
    article_cost["projected_s_all_articles"] = article_cost["ms_per_article"] / 1000 * n_articles_total
    article_cost.to_csv(f"{OUT_DIR}/article_cost.csv", index=False)

    print(f"Articles sampled: {len(articles)} of {n_articles_total:,} available")
    print(f"Median article length: {np.median(full_tok_lens):.0f} FinBERT tokens")
    print(f"Articles longer than FinBERT's 512-token limit: {truncated_share:.1%}")
    display(article_cost.round(2))

# %% [markdown]
# ## 11. Summary for the report
#
# This prints the key numbers in one place. Copy it into the report or send the whole `d3_outputs` folder.

# %%
lines = []
lines.append(f"Hardware: {env['gpu']} | {env['cpu_cores_logical']} CPU threads | {env['ram_gb']} GB RAM")
lines.append(f"Headlines loaded: {len(headlines_raw):,} in {ingest_seconds:.1f}s; universe: {N_HEADLINES:,}")
lines.append(f"FinBERT model load: {finbert_load_seconds:.1f}s")
lines.append("")
lines.append("Sentiment cost at 100%:")
for m in ["VADER", "FinBERT"]:
    r = systems[(systems["method"] == m) & (systems["level"] == 1.0)].iloc[0]
    lines.append(f"  {m:8s} {r['runtime_s']:7.2f}s  {r['headlines_per_s']:9,.0f} headlines/s  "
                 f"peak RAM {r['peak_rss_mb']:,.0f} MB"
                 + (f"  peak GPU {r['peak_gpu_mb']:,.0f} MB" if not np.isnan(r['peak_gpu_mb']) else ""))
lines.append(f"Linear fit R²: VADER {cost_models.loc['VADER','r2']:.4f}, FinBERT {cost_models.loc['FinBERT','r2']:.4f}")
lines.append(f"FinBERT costs {cost_models.loc['FinBERT','FinBERT / VADER cost ratio']:.0f}x more per headline than VADER")
lines.append("")
lines.append(f"Financial only: Accuracy {fin_only['Accuracy']:.3f}, ROC-AUC {fin_only['ROC-AUC']:.3f}")
for m in FEATURE_SETS:
    g = pred_summary[pred_summary["method"] == m].set_index("level")
    aucs = ", ".join(f"{l:.0%}: {g.loc[l, 'ROC-AUC_mean']:.3f}±{g.loc[l, 'ROC-AUC_std']:.3f}" for l in SCALE_LEVELS)
    lines.append(f"{m:16s} ROC-AUC by level -> {aucs}")
summary_text = "\n".join(lines)
print(summary_text)
with open(f"{OUT_DIR}/summary.txt", "w") as f:
    f.write(summary_text)

# %%
# Bundle everything for teammates / the report
import shutil
shutil.make_archive("/content/d3_outputs", "zip", OUT_DIR)
print("Saved /content/d3_outputs.zip")
try:
    from google.colab import files
    files.download("/content/d3_outputs.zip")
except Exception:
    pass
