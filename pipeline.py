# pipeline.py — COMPLETE FINAL VERSION
# FAISS + Save/Load models + 1.7M papers + 60/40 split

import json
import re
import os
import pickle
import numpy as np
import pandas as pd
import faiss
import nltk
import gc
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from concurrent.futures import ThreadPoolExecutor

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ── TEXT CLEANING ────────────────────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|arxiv\.org", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


# ── CATEGORY MAPPING ─────────────────────────────────────────────────────────
def map_category(cat_string):
    cat_lower = str(cat_string).lower()
    if "cs.cv" in cat_lower:
        return "Computer Vision"
    elif "cs.cl" in cat_lower:
        return "Natural Language Processing"
    elif "cs.lg" in cat_lower or "stat.ml" in cat_lower:
        return "Machine Learning"
    elif "cs.ai" in cat_lower:
        return "Artificial Intelligence"
    elif "cs.sy" in cat_lower:
        return "Systems & Control"
    elif "cs.ir" in cat_lower:
        return "Information Retrieval"
    elif "cs.ro" in cat_lower:
        return "Robotics"
    elif "cs.mm" in cat_lower:
        return "Multimedia"
    elif cat_lower.startswith("cs."):
        return "Computer Science"
    elif cat_lower.startswith("stat."):
        return "Statistics"
    elif cat_lower.startswith("math."):
        return "Mathematics"
    elif cat_lower.startswith("physics") or cat_lower.startswith("quant"):
        return "Physics"
    elif cat_lower.startswith("eess."):
        return "Electrical Engineering"
    elif cat_lower.startswith("q-bio"):
        return "Biology"
    else:
        return "Other Science"


# ── LOAD AND TRAIN ────────────────────────────────────────────────────────────
def load_and_train(filepath="arxiv_data.json", limit=1700000, train_ratio=0.6):

    MODEL_DIR = "models"
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    files_to_download = [
        "kw_vec.pkl", "clf.pkl", "clf_vec.pkl", "rec_vec.pkl", "df_meta.pkl", "faiss_index.bin"
    ]
    
    KW_PATH    = os.path.join(MODEL_DIR, "kw_vec.pkl")
    CLF_PATH   = os.path.join(MODEL_DIR, "clf.pkl")
    CLFVEC_PATH= os.path.join(MODEL_DIR, "clf_vec.pkl")
    RECVEC_PATH= os.path.join(MODEL_DIR, "rec_vec.pkl")
    DF_PATH    = os.path.join(MODEL_DIR, "df_meta.pkl")
    FAISS_PATH = os.path.join(MODEL_DIR, "faiss_index.bin")

    # ── STEP 1: CHECK IF SAVED MODELS EXIST ──────────────────────────────────
    all_exist = all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in files_to_download)

    if not all_exist:
        print("Downloading missing models from Hugging Face Hub (itsbk13/arxiv-nlp-recommender)...")
        try:
            from huggingface_hub import hf_hub_download
            import shutil
            for f in files_to_download:
                if not os.path.exists(os.path.join(MODEL_DIR, f)):
                    print(f"Downloading {f}...")
                    downloaded_path = hf_hub_download(repo_id="itsbk13/arxiv-nlp-recommender", filename=f)
                    shutil.copy(downloaded_path, os.path.join(MODEL_DIR, f))
            all_exist = True
            print("✅ All models downloaded successfully.")
        except Exception as e:
            print(f"Failed to download models from Hugging Face: {e}")

    if all_exist:
        print("✅ Saved models found! Loading from disk (instant)...")
        kw_vec      = pickle.load(open(KW_PATH,     "rb"))
        clf         = pickle.load(open(CLF_PATH,    "rb"))
        clf_vec     = pickle.load(open(CLFVEC_PATH, "rb"))
        rec_vec     = pickle.load(open(RECVEC_PATH, "rb"))
        df          = pickle.load(open(DF_PATH,     "rb"))
        faiss_index = faiss.read_index(FAISS_PATH)
        print(f"✅ Loaded {len(df):,} papers | FAISS: {faiss_index.ntotal:,} vectors")
        return df, kw_vec, clf_vec, clf, rec_vec, faiss_index

    # ── STEP 2: TRAIN FROM SCRATCH ────────────────────────────────────────────
    print(f"No saved models found. Training from scratch on {limit:,} papers...")

    records     = []
    valid_count = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            if valid_count >= limit:
                break
            try:
                obj      = json.loads(line)
                title    = obj.get("title",    "").replace("\n", " ").strip()
                abstract = obj.get("abstract", "").replace("\n", " ").strip()
                cat      = obj.get("categories", "").strip()
                if len(title) > 10 and len(abstract) > 50:
                    cleaned = clean_text(abstract)
                    if len(cleaned) > 30:
                        records.append({
                            "title":      title[:250],
                            "abstract":   abstract[:1500],
                            "cleaned":    cleaned,
                            "categories": cat
                        })
                        valid_count += 1
            except Exception:
                continue
            if line_num % 200000 == 0 and line_num > 0:
                print(f"  Scanned {line_num:,} lines | {valid_count:,} valid papers...")

    df = pd.DataFrame(records)
    df["label"] = df["categories"].apply(map_category)
    df = df[df["cleaned"].str.len() > 30].reset_index(drop=True)

    print(f"\nDataset: {len(df):,} papers | {df['label'].nunique()} categories")
    print(df["label"].value_counts().to_string())

    # 60/40 split
    train_df, test_df = train_test_split(
        df, test_size=0.4, random_state=42, stratify=df["label"]
    )
    print(f"\nTrain: {len(train_df):,} | Test: {len(test_df):,}")

    # Keyword TF-IDF
    print("\nFitting keyword TF-IDF...")
    kw_vec = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2),
        min_df=5, max_df=0.92, sublinear_tf=True
    )
    kw_vec.fit(df["cleaned"].fillna(""))

    # Classifier TF-IDF + Naive Bayes
    print("Fitting classifier TF-IDF + Naive Bayes...")
    clf_vec = TfidfVectorizer(
        max_features=25000, ngram_range=(1, 2),
        min_df=5, max_df=0.90, sublinear_tf=True
    )
    X_train = clf_vec.fit_transform(train_df["cleaned"].fillna(""))
    clf     = MultinomialNB(alpha=0.2)
    clf.fit(X_train, train_df["label"])

    X_test = clf_vec.transform(test_df["cleaned"].fillna(""))
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(test_df["label"], y_pred)
    print(f"\n✅ Classifier Accuracy: {acc * 100:.2f}%")
    print(classification_report(test_df["label"], y_pred))

    # FAISS Recommender
    print("Building FAISS index (memory-safe, all 1.7M papers)...")
    rec_vec = TfidfVectorizer(
        max_features=512, ngram_range=(1, 2),
        min_df=3, max_df=0.95, sublinear_tf=True
    )
    rec_mat   = rec_vec.fit_transform(df["cleaned"].fillna(""))
    rec_dense = rec_mat.toarray().astype("float32")
    del rec_mat
    gc.collect()

    faiss.normalize_L2(rec_dense)
    dimension   = rec_dense.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(rec_dense)
    print(f"✅ FAISS index built! {faiss_index.ntotal:,} papers | dim: {dimension}")
    del rec_dense
    gc.collect()

    # ── STEP 3: SAVE ALL MODELS TO DISK ──────────────────────────────────────
    print("\nSaving all models to disk (one-time only)...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    pickle.dump(kw_vec,  open(KW_PATH,     "wb"))
    pickle.dump(clf,     open(CLF_PATH,    "wb"))
    pickle.dump(clf_vec, open(CLFVEC_PATH, "wb"))
    pickle.dump(rec_vec, open(RECVEC_PATH, "wb"))
    pickle.dump(df,      open(DF_PATH,     "wb"))
    faiss.write_index(faiss_index, FAISS_PATH)
    print("✅ Models saved to /models folder! Future runs will load instantly.")

    return df, kw_vec, clf_vec, clf, rec_vec, faiss_index


# ── MODULE 1 — KEYWORD EXTRACTION ────────────────────────────────────────────
def extract_keywords(cleaned_text, kw_vec, top_n=10):
    if not cleaned_text.strip():
        return []
    mat    = kw_vec.transform([cleaned_text])
    names  = kw_vec.get_feature_names_out()
    scores = mat.toarray()[0]
    idx    = np.argsort(scores)[::-1][:top_n]
    return [names[i] for i in idx if scores[i] > 0.01]


# ── MODULE 2 — CLASSIFICATION ─────────────────────────────────────────────────
def classify(cleaned_text, clf_vec, clf):
    vec      = clf_vec.transform([cleaned_text])
    category = clf.predict(vec)[0]
    conf     = round(float(clf.predict_proba(vec).max()) * 100, 1)
    return category, conf


# ── MODULE 3 — RECOMMENDATION (FAISS) ────────────────────────────────────────
def recommend(raw_text, df, rec_vec, faiss_index, top_n=3):
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []
    q_vec = rec_vec.transform([cleaned]).toarray().astype("float32")
    faiss.normalize_L2(q_vec)
    scores, indices = faiss_index.search(q_vec, top_n)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0 and score > 0.05:
            results.append({
                "title":    df.iloc[idx]["title"],
                "category": df.iloc[idx]["label"],
                "snippet":  df.iloc[idx]["abstract"][:200] + "...",
                "score":    round(float(score) * 100, 2)
            })
    return results


# ── FULL PIPELINE (Modules 1 & 2 run in PARALLEL) ────────────────────────────
def run_pipeline(raw_text, df, kw_vec, clf_vec, clf, rec_vec, faiss_index):
    cleaned = clean_text(raw_text)
    with ThreadPoolExecutor() as ex:
        f_kw  = ex.submit(extract_keywords, cleaned, kw_vec)
        f_cat = ex.submit(classify, cleaned, clf_vec, clf)
        keywords       = f_kw.result()
        category, conf = f_cat.result()
    recs = recommend(raw_text, df, rec_vec, faiss_index)
    return keywords, category, conf, recs