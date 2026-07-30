# app.py — FULLY UPDATED VERSION (works with new pipeline.py)
# Run: streamlit run app.py

import streamlit as st
import io
import os

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Paper Auto-Tagger & Recommender",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0a0f1e; }
.hero-title {
    font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #22d3ee, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2rem;
}
.hero-sub { text-align: center; color: #64748b; font-size: 0.95rem; margin-bottom: 2rem; }
.section-header {
    font-size: 1.05rem; font-weight: 700; color: #e2e8f0;
    margin-bottom: 0.6rem; display: flex; align-items: center; gap: 8px;
}
.card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid #1e3a5f; border-radius: 16px; padding: 1.4rem 1.6rem; margin: 0.5rem 0;
}
.tag-pill {
    display: inline-block;
    background: linear-gradient(135deg, #6366f1, #22d3ee);
    color: white; padding: 6px 18px; border-radius: 30px;
    font-weight: 700; font-size: 1.1rem; margin-bottom: 0.4rem;
}
.conf-text { color: #94a3b8; font-size: 0.85rem; margin-top: 0.3rem; }
.kw-chip {
    display: inline-block; background: #1e3a5f; color: #93c5fd;
    padding: 5px 13px; border-radius: 20px; font-size: 0.82rem;
    margin: 3px; border: 1px solid #2563eb44;
}
.rec-card {
    background: linear-gradient(145deg, #0f2132, #0a0f1e);
    border: 1px solid #22d3ee33; border-left: 4px solid #22d3ee;
    border-radius: 12px; padding: 1rem 1.3rem; margin: 0.6rem 0;
}
.rec-title  { color: #f1f5f9; font-weight: 600; font-size: 0.95rem; }
.rec-snippet{ color: #64748b; font-size: 0.8rem; line-height: 1.5; margin: 0.4rem 0; }
.rec-meta   { color: #22d3ee; font-size: 0.8rem; }
.rec-score  { color: #a78bfa; font-size: 0.8rem; }
.metric-box { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 0.8rem; text-align: center; }
.metric-val   { font-size: 1.6rem; font-weight: 800; color: #6366f1; }
.metric-label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; }
.unique-box {
    background: linear-gradient(135deg, #1e1b4b, #0c1445);
    border: 1px solid #4f46e588; border-radius: 14px;
    padding: 1rem 1.4rem; margin-top: 1.2rem;
    color: #a5b4fc; font-size: 0.85rem; line-height: 1.6;
}
.warn-box {
    background: #1c1a0e; border: 1px solid #ca8a0488;
    border-left: 4px solid #ca8a04; border-radius: 10px;
    padding: 0.8rem 1.2rem; color: #fde68a; font-size: 0.83rem;
}
div[data-testid="stTabs"] button {
    background: #1e293b !important; color: #94a3b8 !important;
    border-radius: 8px !important; font-weight: 500 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(135deg, #6366f1, #22d3ee) !important;
    color: white !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #22d3ee) !important;
    color: white !important; font-weight: 700 !important;
    border: none !important; border-radius: 12px !important;
    padding: 0.7rem 2rem !important; font-size: 1rem !important;
    transition: all 0.3s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.4) !important;
}
</style>
""", unsafe_allow_html=True)

# ── HERO ───────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🔬 Research Paper Auto-Tagger & Recommender</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Team Genesis · NLP Mini Project · TF-IDF · Naive Bayes · Cosine Similarity</div>', unsafe_allow_html=True)

# ── DATASET CHECK ──────────────────────────────────────────────────────────────
if not os.path.exists("arxiv_data.json"):
    st.error("⚠️ **Dataset not found!**")
    st.markdown("""
    **Steps to fix:**
    1. Go to 👉 [https://www.kaggle.com/datasets/Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv)
    2. Download the dataset
    3. Rename the file to `arxiv_data.json`
    4. Place it in the same folder as `app.py`
    5. Restart the app
    """)
    st.stop()

# ── IMPORT PIPELINE ────────────────────────────────────────────────────────────
from pipeline import load_and_train, run_pipeline, clean_text

# ── LOAD + CACHE MODELS ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Loading & training on full ArXiv dataset... (first run only, takes ~15-25 min for 1.7M papers)")
def init():
    return load_and_train(
        filepath="arxiv_data.json",
        limit=1700000,
        train_ratio=0.6
    )

df, kw_vec, clf_vec, clf, rec_vec, faiss_index = init()

num_categories = df["label"].nunique()

# ── STATS BAR ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{len(df):,}</div><div class="metric-label">Papers Trained</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-box"><div class="metric-val">{num_categories}</div><div class="metric-label">Categories</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-box"><div class="metric-val">3</div><div class="metric-label">NLP Tasks</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="metric-box"><div class="metric-val">&lt;1s</div><div class="metric-label">Response Time</div></div>', unsafe_allow_html=True)

st.divider()

# ── INPUT TABS ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📥 Input — Choose any one method</div>', unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["📝  Paste Abstract", "📄  Upload PDF", "🔍  Enter Title / Topic"])

raw_input = ""

with tab1:
    txt = st.text_area(
        "Paste your research paper abstract:",
        height=160,
        placeholder="e.g. This paper presents a transformer-based model for natural language understanding using attention mechanisms..."
    )
    if txt.strip():
        raw_input = txt

with tab2:
    try:
        import pdfplumber
        pdf_file = st.file_uploader("Upload a Research Paper PDF", type=["pdf"])
        if pdf_file:
            with st.spinner("Extracting text from PDF..."):
                text = ""
                with pdfplumber.open(io.BytesIO(pdf_file.read())) as pdf:
                    for page in pdf.pages[:5]:
                        t = page.extract_text()
                        if t:
                            text += t + " "
            if text.strip():
                st.success(f"✅ Extracted **{len(text.split())} words** from PDF")
                with st.expander("Preview extracted text"):
                    st.write(text[:600] + "...")
                raw_input = text
            else:
                st.warning("Could not extract text from this PDF. Try a different file.")
    except ImportError:
        st.markdown('<div class="warn-box">📦 PDF support not installed. Run: <code>pip install pdfplumber</code> then restart.</div>', unsafe_allow_html=True)

with tab3:
    title = st.text_input(
        "Enter a paper title or research topic:",
        placeholder="e.g. Attention mechanism in neural machine translation"
    )
    if title.strip():
        raw_input = title

# ── ANALYZE BUTTON ─────────────────────────────────────────────────────────────
st.divider()
col_btn, _ = st.columns([1, 3])
with col_btn:
    go = st.button("🚀  Analyze Paper", use_container_width=True)

# ── RESULTS ────────────────────────────────────────────────────────────────────
if go:
    if not raw_input.strip():
        st.warning("⚠️ Please provide input in one of the three tabs above!")
    else:
        with st.spinner("⚙️ Running NLP pipeline (keyword extraction + classification + recommendation)..."):
            keywords, category, conf, recs = run_pipeline(
                raw_input, df, kw_vec, clf_vec, clf, rec_vec, faiss_index
            )

        st.divider()
        st.markdown("## 📊 Results")

        left, right = st.columns(2)

        with left:
            st.markdown('<div class="section-header">🏷️ Auto-Tag — Predicted Category</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="card">
                <div class="tag-pill">{category}</div>
                <div class="conf-text">Model Confidence: <strong style="color:#e2e8f0;">{conf}%</strong></div>
                <div class="conf-text" style="margin-top:0.5rem;">
                    Classified using <strong style="color:#e2e8f0;">Multinomial Naive Bayes</strong>
                    trained on <strong style="color:#e2e8f0;">{int(len(df)*0.6):,} papers</strong>
                    (60% of {len(df):,} total)
                </div>
            </div>""", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="section-header">🔑 Extracted Keywords</div>', unsafe_allow_html=True)
            if keywords:
                chips = "".join([f'<span class="kw-chip">{k}</span>' for k in keywords])
            else:
                chips = '<span style="color:#64748b;">No strong keywords found — try a longer abstract.</span>'
            st.markdown(f"""
            <div class="card">
                {chips}
                <div class="conf-text" style="margin-top:0.7rem;">
                    Extracted using <strong style="color:#e2e8f0;">TF-IDF</strong>
                    — top {len(keywords)} terms ranked by importance score
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header" style="margin-top:1.2rem;">📚 Top 3 Similar Papers — Cosine Similarity</div>', unsafe_allow_html=True)

        if recs:
            for i, r in enumerate(recs, 1):
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-title">{i}. {r['title']}</div>
                    <div class="rec-snippet">{r['snippet']}</div>
                    <span class="rec-meta">📂 {r['category']}</span>
                    &nbsp;&nbsp;&nbsp;
                    <span class="rec-score">🎯 Similarity: {r['score']}%</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">⚠️ No similar papers found above threshold. Try a longer or more specific abstract.</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="unique-box">
        💡 <strong style="color:#c7d2fe;">Why this system stands out:</strong><br>
        Unlike Semantic Scholar or ResearchRabbit, this pipeline works <strong>fully offline</strong>,
        requires <strong>no GPU</strong>, accepts <strong>PDF + abstract + title</strong> as input,
        and performs <strong>3 NLP tasks simultaneously</strong> (auto-tagging, keyword extraction,
        recommendation) in under 1 second — trained on <strong>1.7M ArXiv papers</strong>
        with 60/40 train-test split, all on a standard laptop.
        </div>""", unsafe_allow_html=True)
