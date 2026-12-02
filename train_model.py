"""Train and evaluate the scam classifier.  Run:  python train_model.py
Dataset priority: data/fake_job_postings.csv (EMSCAD) > data/jobs.csv (text,label) > demo dataset."""
import json
import re
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from modules.preprocessing import clean_text
from modules import demo_data

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"


def load_dataset():
    emscad, custom, demo = DATA / "fake_job_postings.csv", DATA / "jobs.csv", DATA / "demo_dataset.csv"
    if emscad.exists():
        df = pd.read_csv(emscad)
        cols = [c for c in ["title", "company_profile", "description", "requirements", "benefits"] if c in df]
        return pd.DataFrame({"text": df[cols].fillna("").agg(" ".join, axis=1), "label": df["fraudulent"]}), \
            "EMSCAD fake_job_postings.csv", False
    if custom.exists():
        return pd.read_csv(custom)[["text", "label"]], "data/jobs.csv (user-provided)", False
    if not demo.exists():
        demo_data.write_demo_csv(demo)
    return pd.read_csv(demo)[["text", "label"]], "DEMO synthetic dataset (illustrative only)", True


def validate(df):
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    assert set(df["label"].unique()) <= {0, 1}, "labels must be 0 (genuine) or 1 (fraudulent)"
    df["clean"] = df["text"].astype(str).map(clean_text)
    df = df[df["clean"].str.len() > 10].drop_duplicates(subset="clean")  # duplicates would leak across split
    assert df["label"].nunique() == 2, "need both classes"
    assert len(df) >= 50, "need at least 50 usable rows"
    return df


def sentence_overlap(train_texts, test_texts):
    """Leakage indicator: % of distinct test sentences (digits masked) that also occur in the training set."""
    split = lambda ts: {re.sub(r"\d+", "N", x.strip().lower()) for t in ts
                        for x in re.split(r"(?<=[.!?])\s+", t) if len(x.strip()) > 15}
    tr, te = split(train_texts), split(test_texts)
    return round(100 * len(tr & te) / max(1, len(te)), 1)


def main():
    raw, name, is_demo = load_dataset()
    df = validate(raw)
    X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], df["label"], test_size=0.2,
                                              stratify=df["label"], random_state=42)
    # Cross-validation uses a Pipeline so TF-IDF is re-fit inside each fold (no leakage).
    make = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                 LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv = cross_val_score(make(), X_tr, y_tr, cv=5, scoring="f1")
    # Final model: vectorizer fitted on TRAIN ONLY, then applied to test.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(X_tr), y_tr)
    pred = clf.predict(vec.transform(X_te))
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    metrics = {"dataset": name, "is_demo": is_demo, "rows": int(len(df)),
               "class_counts": {"genuine": int((df.label == 0).sum()), "fraudulent": int((df.label == 1).sum())},
               "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
               "accuracy": float(accuracy_score(y_te, pred)), "precision": float(p), "recall": float(r),
               "f1": float(f), "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
               "test_sentence_overlap_pct": sentence_overlap(df.loc[X_tr.index, "text"].astype(str), df.loc[X_te.index, "text"].astype(str)),
               "cv_f1_mean": float(cv.mean()), "cv_f1_std": float(cv.std()),
               "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    MODELS.mkdir(exist_ok=True)
    joblib.dump(vec, MODELS / "vectorizer.joblib")
    joblib.dump(clf, MODELS / "model.joblib")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    from modules import ml_model
    ml_model.reset_cache()
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
