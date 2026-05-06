"""
============================================================
  Wine Quality Prediction from Sommelier Reviews
  NLP + Classical ML Pipeline
  IEEE Project — 2025
============================================================

SETUP (run once in terminal / Colab):
    pip install sentence-transformers scikit-learn xgboost shap
                pandas numpy matplotlib seaborn zipfile36

DATASET: Place archive.zip in the same folder, or update ZIP_PATH below.
"""

# ─────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────
import os, re, zipfile, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score, ConfusionMatrixDisplay
)
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans"})

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ZIP_PATH     = "archive.zip"          # ← update if needed
RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_JOBS       = -1                     # use all CPU cores
USE_SBERT    = False                   # set False if sentence-transformers not installed

# Quality label thresholds (Wine Enthusiast standard)
# 80-86 → Good | 87-89 → Very Good | 90-92 → Excellent | 93-100 → Outstanding
LABEL_BINS   = [79, 86, 89, 92, 100]
LABEL_NAMES  = ["Good", "Very Good", "Excellent", "Outstanding"]

OUTPUT_DIR   = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# SECTION 1 — DATA LOADING & CLEANING
# ═══════════════════════════════════════════════════════════════

def load_dataset(zip_path: str) -> pd.DataFrame:
    """Load and concatenate all CSVs from the zip archive."""
    print("📦 Loading dataset …")
    dfs = []
    with zipfile.ZipFile(zip_path) as z:
        csv_files = [f for f in z.namelist() if f.endswith(".csv")]
        print(f"   Found {len(csv_files)} CSV files")
        for name in csv_files:
            with z.open(name) as f:
                df = pd.read_csv(f, low_memory=False)
                dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    print(f"   Raw shape: {full.shape}")
    return full


def clean_price(price_series: pd.Series) -> pd.Series:
    """Convert '$88' → 88.0, keeping NaN for missing or non-numeric."""
    cleaned = (
        price_series.astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
        .str.strip()
    )
    cleaned = cleaned.replace("", np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_alcohol(alc_series: pd.Series) -> pd.Series:
    """Convert '13.4%' → 13.4, keeping NaN for non-numeric."""
    cleaned = (
        alc_series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace("nan", np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_vintage(vintage_series: pd.Series) -> pd.Series:
    """
    Extract a 4-digit year from Vintage column.
    Handles integers, floats, strings like '2016', '2016.0',
    and ignores garbage like 'Hess Family Wine Estates'.
    """
    extracted = (
        vintage_series.astype(str)
        .str.extract(r"((?:19|20)\d{2})", expand=False)
    )
    result = pd.to_numeric(extracted, errors="coerce")
    # Sanity check: only keep years in [1900, 2025]
    result = result.where(result.between(1900, 2025), other=np.nan)
    return result


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning + feature creation pipeline."""
    print("\n🔧 Preprocessing …")

    # ── Basic cleaning ──────────────────────────────────────────
    df = df.copy()
    df["Rating"]   = pd.to_numeric(df["Rating"].astype(str).str.strip(), errors="coerce")
    df["Vintage"]  = clean_vintage(df["Vintage"])
    df["Price"]    = clean_price(df["Price"])
    df["Alcohol"]  = clean_alcohol(df["Alcohol"])

    # Drop rows with missing description or rating (our core variables)
    df = df.dropna(subset=["Description", "Rating"]).reset_index(drop=True)

    # Remove duplicate descriptions
    df = df.drop_duplicates(subset=["Description"]).reset_index(drop=True)

    # ── Quality label (4-class target) ──────────────────────────
    df["Quality"] = pd.cut(
        df["Rating"],
        bins=LABEL_BINS,
        labels=LABEL_NAMES
    ).astype(str)

    # ── Text feature: description length ────────────────────────
    df["desc_word_count"] = df["Description"].str.split().str.len()
    df["desc_char_count"] = df["Description"].str.len()

    # ── Metadata features ───────────────────────────────────────
    df["log_price"]    = np.log1p(df["Price"].fillna(df["Price"].median()))
    df["wine_age"]     = 2024 - df["Vintage"].fillna(df["Vintage"].median())
    df["alcohol_pct"]  = df["Alcohol"].fillna(df["Alcohol"].median())

    # Encode top-N categorical features
    for col, n in [("Country", 20), ("Variety", 25), ("Province", 30)]:
        top = df[col].value_counts().nlargest(n).index
        df[col + "_enc"] = df[col].where(df[col].isin(top), other="Other")
        df[col + "_enc"] = LabelEncoder().fit_transform(
            df[col + "_enc"].astype(str)
        )

    print(f"   Clean shape: {df.shape}")
    print(f"   Class distribution:\n{df['Quality'].value_counts().to_string()}")
    return df


# ═══════════════════════════════════════════════════════════════
# SECTION 2 — EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════

def plot_eda(df: pd.DataFrame):
    """Generate and save EDA figures."""
    print("\n📊 Generating EDA plots …")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Exploratory Data Analysis — Wine Reviews", fontsize=15, fontweight="bold")

    # 1. Rating distribution
    ax = axes[0, 0]
    df["Rating"].plot.hist(bins=21, ax=ax, color="#4C72B0", edgecolor="white")
    ax.set_title("Rating distribution")
    ax.set_xlabel("Rating (pts)")
    ax.set_ylabel("Count")
    for x in LABEL_BINS[1:-1]:
        ax.axvline(x, color="tomato", lw=1.2, ls="--", alpha=0.7)

    # 2. Quality class balance
    ax = axes[0, 1]
    order = LABEL_NAMES
    counts = df["Quality"].value_counts().reindex(order)
    bars = ax.bar(order, counts.values, color=["#4C72B0","#55A868","#C44E52","#8172B2"])
    ax.set_title("Quality class balance")
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"{v:,}", ha="center", va="bottom", fontsize=9)

    # 3. Price vs Rating
    ax = axes[0, 2]
    sample = df.dropna(subset=["Price"]).sample(min(5000, len(df)), random_state=RANDOM_STATE)
    ax.scatter(sample["Price"], sample["Rating"], alpha=0.15, s=8, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_title("Price vs Rating (log scale)")
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Rating (pts)")
    # Trend line
    z = np.polyfit(np.log1p(sample["Price"]), sample["Rating"], 1)
    xp = np.linspace(sample["Price"].min(), sample["Price"].max(), 300)
    ax.plot(xp, np.poly1d(z)(np.log1p(xp)), "tomato", lw=1.5, alpha=0.8)

    # 4. Description length by quality
    ax = axes[1, 0]
    for q in order:
        sub = df[df["Quality"] == q]["desc_word_count"]
        ax.hist(sub, bins=30, alpha=0.55, label=q)
    ax.set_title("Description length by quality")
    ax.set_xlabel("Word count")
    ax.legend(fontsize=8)

    # 5. Top 10 countries by review count
    ax = axes[1, 1]
    top_c = df["Country"].value_counts().head(10)
    top_c.plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Top 10 countries by review count")
    ax.set_xlabel("Number of reviews")
    ax.invert_yaxis()

    # 6. Avg rating per top variety
    ax = axes[1, 2]
    top_v = (
        df.groupby("Variety")["Rating"]
        .agg(["mean", "count"])
        .query("count >= 500")
        .nlargest(10, "mean")
    )
    top_v["mean"].plot.barh(ax=ax, color="#55A868")
    ax.set_title("Top 10 varieties by avg rating\n(min 500 reviews)")
    ax.set_xlabel("Average rating")
    ax.invert_yaxis()
    ax.set_xlim(85, 92)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/eda_plots.png"
    plt.savefig(path, bbox_inches="tight")
    plt.show()
    print(f"   Saved → {path}")


# ═══════════════════════════════════════════════════════════════
# SECTION 3 — FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════

METADATA_COLS = [
    "log_price", "wine_age", "alcohol_pct", "desc_word_count",
    "Country_enc", "Variety_enc", "Province_enc"
]


def build_tfidf_features(X_train_text, X_test_text, max_features=15000, ngram_range=(1, 2)):
    """TF-IDF with sublinear TF and dimensionality reduction via LSA."""
    print("\n📝 Building TF-IDF features …")
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
        strip_accents="unicode"
    )
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf  = tfidf.transform(X_test_text)
    print(f"   TF-IDF shape: {X_train_tfidf.shape}")
    return tfidf, X_train_tfidf, X_test_tfidf


def build_sbert_features(texts_train, texts_test, batch_size=64):
    """
    Encode texts with Sentence-BERT (all-MiniLM-L6-v2).
    Falls back gracefully if sentence-transformers is not installed.
    """
    try:
        from sentence_transformers import SentenceTransformer
        print("\n🤖 Building SBERT embeddings (this may take a few minutes) …")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb_train = model.encode(
            list(texts_train), batch_size=batch_size,
            show_progress_bar=True, convert_to_numpy=True
        )
        emb_test = model.encode(
            list(texts_test),  batch_size=batch_size,
            show_progress_bar=True, convert_to_numpy=True
        )
        print(f"   SBERT embedding shape: {emb_train.shape}")
        return emb_train, emb_test
    except ImportError:
        print("   ⚠️  sentence-transformers not found — skipping SBERT pipeline.")
        return None, None


def add_metadata(sparse_matrix, df_meta: pd.DataFrame) -> np.ndarray:
    """Concatenate sparse TF-IDF matrix with dense metadata features."""
    scaler = StandardScaler()
    meta_scaled = scaler.fit_transform(df_meta.values)
    meta_sparse  = sp.csr_matrix(meta_scaled)
    return sp.hstack([sparse_matrix, meta_sparse], format="csr"), scaler


# ═══════════════════════════════════════════════════════════════
# SECTION 4 — MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════

def evaluate_model(name, model, X_train, X_test, y_train, y_test,
                   cv: StratifiedKFold = None) -> dict:
    """Fit, evaluate, and return metrics dict."""
    print(f"\n   ▶ {name}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc   = accuracy_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred, average="macro")
    f1_w  = f1_score(y_test, y_pred, average="weighted")

    # Cross-validation on training set
    cv_scores = None
    if cv is not None:
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=cv, scoring="f1_macro", n_jobs=N_JOBS)
        print(f"     CV F1-macro: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print(f"     Test Accuracy:   {acc:.4f}")
    print(f"     Test F1-macro:   {f1:.4f}")
    print(f"     Test F1-weighted:{f1_w:.4f}")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, digits=3))

    return {
        "model_name"  : name,
        "model"       : model,
        "y_pred"      : y_pred,
        "accuracy"    : acc,
        "f1_macro"    : f1,
        "f1_weighted" : f1_w,
        "cv_mean"     : cv_scores.mean() if cv_scores is not None else None,
        "cv_std"      : cv_scores.std()  if cv_scores is not None else None,
    }


def run_all_pipelines(df: pd.DataFrame) -> dict:
    """Run the full comparison: TF-IDF models, SBERT models, hybrid."""

    # ── Target encoding ─────────────────────────────────────────
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_NAMES)
    df["label"] = pd.Categorical(df["Quality"], categories=LABEL_NAMES, ordered=True).codes

    X_text = df["Description"]
    y      = df["label"].values
    X_meta = df[METADATA_COLS].fillna(0)

    # ── Train / test split (stratified) ─────────────────────────
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    y_train, y_test = y[idx_train], y[idx_test]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ── TF-IDF features ─────────────────────────────────────────
    tfidf, X_tfidf_train, X_tfidf_test = build_tfidf_features(
        X_text.iloc[idx_train], X_text.iloc[idx_test]
    )

    # ── Metadata features ────────────────────────────────────────
    scaler = StandardScaler()
    X_meta_train = scaler.fit_transform(X_meta.iloc[idx_train].values)
    X_meta_test  = scaler.transform(X_meta.iloc[idx_test].values)
    X_meta_sparse_train = sp.csr_matrix(X_meta_train)
    X_meta_sparse_test  = sp.csr_matrix(X_meta_test)

    # Hybrid = TF-IDF + metadata
    X_hybrid_train = sp.hstack([X_tfidf_train, X_meta_sparse_train], format="csr")
    X_hybrid_test  = sp.hstack([X_tfidf_test,  X_meta_sparse_test],  format="csr")

    results = {}

    # ── Pipeline A: TF-IDF only ──────────────────────────────────
    print("\n" + "═"*55)
    print("  PIPELINE A — TF-IDF + Classical ML")
    print("═"*55)

    results["LR_tfidf"] = evaluate_model(
        "Logistic Regression (TF-IDF)",
        LogisticRegression(C=5.0, max_iter=1000, solver="saga",
                           multi_class="multinomial", n_jobs=N_JOBS),
        X_tfidf_train, X_tfidf_test, y_train, y_test, cv
    )

    results["SVM_tfidf"] = evaluate_model(
        "LinearSVC (TF-IDF)",
        LinearSVC(C=1.0, max_iter=3000),
        X_tfidf_train, X_tfidf_test, y_train, y_test, cv
    )

    results["RF_tfidf"] = evaluate_model(
        "Random Forest (TF-IDF)",
        RandomForestClassifier(n_estimators=300, max_depth=25,
                               min_samples_leaf=3, n_jobs=N_JOBS,
                               random_state=RANDOM_STATE),
        X_tfidf_train, X_tfidf_test, y_train, y_test, cv
    )

    # ── Pipeline B: SBERT embeddings ─────────────────────────────
    if USE_SBERT:
        print("\n" + "═"*55)
        print("  PIPELINE B — Sentence-BERT Embeddings + ML")
        print("═"*55)

        emb_train, emb_test = build_sbert_features(
            X_text.iloc[idx_train], X_text.iloc[idx_test]
        )

        if emb_train is not None:
            try:
                from xgboost import XGBClassifier
                results["XGB_sbert"] = evaluate_model(
                    "XGBoost (SBERT)",
                    XGBClassifier(n_estimators=400, max_depth=6,
                                  learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, use_label_encoder=False,
                                  eval_metric="mlogloss", n_jobs=N_JOBS,
                                  random_state=RANDOM_STATE),
                    emb_train, emb_test, y_train, y_test, cv
                )
            except ImportError:
                print("   ⚠️  xgboost not installed — using GradientBoosting instead")
                results["GBT_sbert"] = evaluate_model(
                    "GradientBoosting (SBERT)",
                    GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                               learning_rate=0.05, random_state=RANDOM_STATE),
                    emb_train, emb_test, y_train, y_test
                )

            results["LR_sbert"] = evaluate_model(
                "Logistic Regression (SBERT)",
                LogisticRegression(C=5.0, max_iter=1000, solver="lbfgs",
                                   multi_class="multinomial", n_jobs=N_JOBS),
                emb_train, emb_test, y_train, y_test, cv
            )

            # ── Pipeline C: Hybrid SBERT + metadata ──────────────
            print("\n" + "═"*55)
            print("  PIPELINE C — Hybrid (SBERT + Metadata)")
            print("═"*55)

            X_hybrid_sbert_train = np.hstack([emb_train, X_meta_train])
            X_hybrid_sbert_test  = np.hstack([emb_test,  X_meta_test])

            results["LR_hybrid_sbert"] = evaluate_model(
                "Logistic Regression (SBERT + Metadata)",
                LogisticRegression(C=5.0, max_iter=1000, solver="lbfgs",
                                   multi_class="multinomial", n_jobs=N_JOBS),
                X_hybrid_sbert_train, X_hybrid_sbert_test, y_train, y_test, cv
            )

    # ── Pipeline D: Hybrid TF-IDF + metadata ─────────────────────
    print("\n" + "═"*55)
    print("  PIPELINE D — Hybrid (TF-IDF + Metadata)")
    print("═"*55)

    results["LR_hybrid_tfidf"] = evaluate_model(
        "Logistic Regression (TF-IDF + Metadata)",
        LogisticRegression(C=5.0, max_iter=1000, solver="saga",
                           multi_class="multinomial", n_jobs=N_JOBS),
        X_hybrid_train, X_hybrid_test, y_train, y_test, cv
    )

    results["SVM_hybrid_tfidf"] = evaluate_model(
        "LinearSVC (TF-IDF + Metadata)",
        LinearSVC(C=1.0, max_iter=3000),
        X_hybrid_train, X_hybrid_test, y_train, y_test, cv
    )

    # Save auxiliary objects for later interpretation
    results["_aux"] = {
        "tfidf": tfidf, "scaler": scaler,
        "X_tfidf_train": X_tfidf_train, "X_tfidf_test": X_tfidf_test,
        "y_train": y_train, "y_test": y_test,
        "idx_train": idx_train, "idx_test": idx_test,
        "df": df
    }

    return results


# ═══════════════════════════════════════════════════════════════
# SECTION 5 — VISUALISATION OF RESULTS
# ═══════════════════════════════════════════════════════════════

def plot_model_comparison(results: dict):
    """Bar chart comparing all models on accuracy and F1-macro."""
    print("\n📊 Plotting model comparison …")

    model_results = {k: v for k, v in results.items() if not k.startswith("_")}
    names    = [v["model_name"] for v in model_results.values()]
    acc      = [v["accuracy"]   for v in model_results.values()]
    f1_macro = [v["f1_macro"]   for v in model_results.values()]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(names)*1.5), 6))
    bars1 = ax.bar(x - width/2, acc,      width, label="Accuracy",  color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width/2, f1_macro, width, label="F1-macro",  color="#C44E52", alpha=0.85)

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Accuracy & F1-macro (test set)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/model_comparison.png"
    plt.savefig(path, bbox_inches="tight")
    plt.show()
    print(f"   Saved → {path}")


def plot_confusion_matrices(results: dict):
    """Confusion matrices for best models in each pipeline."""
    aux = results["_aux"]
    y_test = aux["y_test"]

    # Pick models to display (adjust keys if SBERT not run)
    candidates = ["LR_tfidf", "SVM_tfidf", "LR_hybrid_tfidf"]
    if "LR_sbert" in results:
        candidates.append("LR_sbert")
    if "LR_hybrid_sbert" in results:
        candidates.append("LR_hybrid_sbert")

    n = len(candidates)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, candidates):
        if key not in results:
            continue
        cm = confusion_matrix(y_test, results[key]["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(results[key]["model_name"], fontsize=9)
        ax.set_xticklabels(LABEL_NAMES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(LABEL_NAMES, fontsize=8)

    fig.suptitle("Confusion Matrices (test set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/confusion_matrices.png"
    plt.savefig(path, bbox_inches="tight")
    plt.show()
    print(f"   Saved → {path}")


def plot_top_tfidf_words(results: dict, top_n: int = 15):
    """
    For the best TF-IDF model (Logistic Regression), display the most
    discriminative n-grams per quality class using log-odds coefficients.
    """
    print("\n📝 Plotting top TF-IDF discriminative words …")
    aux    = results["_aux"]
    tfidf  = aux["tfidf"]
    model  = results["LR_tfidf"]["model"]

    # model.coef_ shape: (n_classes, n_features)
    feature_names = np.array(tfidf.get_feature_names_out())
    n_classes = len(LABEL_NAMES)

    fig, axes = plt.subplots(1, n_classes, figsize=(5*n_classes, 6), sharey=False)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    for i, (ax, cls_name) in enumerate(zip(axes, LABEL_NAMES)):
        coef = model.coef_[i]
        top_idx = np.argsort(coef)[-top_n:][::-1]
        top_words  = feature_names[top_idx]
        top_scores = coef[top_idx]

        ax.barh(range(top_n), top_scores[::-1], color=colors[i], alpha=0.8)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_words[::-1], fontsize=9)
        ax.set_title(f"Class: {cls_name}", fontweight="bold", color=colors[i])
        ax.set_xlabel("Log-odds coefficient")
        ax.axvline(0, color="gray", lw=0.8, ls="--")

    fig.suptitle("Most discriminative words per quality class (TF-IDF LR)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/tfidf_top_words.png"
    plt.savefig(path, bbox_inches="tight")
    plt.show()
    print(f"   Saved → {path}")


def plot_shap_analysis(results: dict, n_samples: int = 500):
    """
    SHAP analysis on the best TF-IDF Logistic Regression model.
    Uses a sparse background summary to handle large TF-IDF matrices.
    """
    try:
        import shap
    except ImportError:
        print("\n⚠️  shap not installed — skipping SHAP analysis. pip install shap")
        return

    print("\n🔍 Running SHAP analysis (this may take a minute) …")
    aux     = results["_aux"]
    model   = results["LR_tfidf"]["model"]
    X_test  = aux["X_tfidf_test"]
    tfidf   = aux["tfidf"]

    # Sample for speed
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(
        X_test.shape[0], min(n_samples, X_test.shape[0]), replace=False
    )
    X_sample = X_test[sample_idx]

    # Linear explainer is exact for linear models
    explainer   = shap.LinearExplainer(model, X_test, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_sample)

    feature_names = tfidf.get_feature_names_out()

    # One plot per class
    for i, cls in enumerate(LABEL_NAMES):
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values[i], X_sample.toarray(),
            feature_names=feature_names,
            max_display=20, show=False
        )
        plt.title(f"SHAP — class: {cls}", fontsize=12, fontweight="bold")
        path = f"{OUTPUT_DIR}/shap_{cls.lower().replace(' ','_')}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f"   Saved → {path}")


# ═══════════════════════════════════════════════════════════════
# SECTION 6 — RESULTS SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════

def print_summary_table(results: dict):
    """Print a clean markdown-style results table."""
    model_results = {k: v for k, v in results.items() if not k.startswith("_")}

    print("\n" + "═"*80)
    print("  RESULTS SUMMARY")
    print("═"*80)
    header = f"{'Model':<42} {'Accuracy':>9} {'F1-macro':>9} {'F1-weighted':>12} {'CV F1':>10}"
    print(header)
    print("-"*80)

    rows = []
    for v in model_results.values():
        cv_str = f"{v['cv_mean']:.4f}±{v['cv_std']:.4f}" if v["cv_mean"] else "  —"
        row = (
            v["model_name"][:42],
            f"{v['accuracy']:.4f}",
            f"{v['f1_macro']:.4f}",
            f"{v['f1_weighted']:.4f}",
            cv_str
        )
        rows.append(row)
        print(f"{row[0]:<42} {row[1]:>9} {row[2]:>9} {row[3]:>12} {row[4]:>14}")

    # Best model
    best = max(model_results.values(), key=lambda v: v["f1_macro"])
    print("─"*80)
    print(f"  🏆 Best model: {best['model_name']}  (F1-macro = {best['f1_macro']:.4f})")
    print("═"*80)

    # Save as CSV
    df_res = pd.DataFrame([
        {
            "Model": v["model_name"],
            "Accuracy": round(v["accuracy"], 4),
            "F1_macro": round(v["f1_macro"], 4),
            "F1_weighted": round(v["f1_weighted"], 4),
            "CV_F1_mean": round(v["cv_mean"], 4) if v["cv_mean"] else None,
            "CV_F1_std":  round(v["cv_std"],  4) if v["cv_std"]  else None,
        }
        for v in model_results.values()
    ])
    path = f"{OUTPUT_DIR}/results_summary.csv"
    df_res.to_csv(path, index=False)
    print(f"\n  Results saved to → {path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Wine Quality Prediction — NLP + ML Pipeline")
    print("=" * 60)

    # 1. Load & clean
    df_raw  = load_dataset(ZIP_PATH)
    df      = preprocess(df_raw)

    # 2. EDA
    plot_eda(df)

    # 3. Train all models
    results = run_all_pipelines(df)

    # 4. Results table
    print_summary_table(results)

    # 5. Visualisations
    plot_model_comparison(results)
    plot_confusion_matrices(results)
    plot_top_tfidf_words(results)

    # 6. SHAP (optional — requires `pip install shap`)
    plot_shap_analysis(results)

    print("\n✅ Pipeline complete! All outputs saved in ./outputs/")


if __name__ == "__main__":
    main()
