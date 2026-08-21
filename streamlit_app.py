import streamlit as st
import numpy as np
import json
import tensorflow as tf
from cgr_generator import chaos_game_representation, chunk_sequence

st.set_page_config(
    page_title="GenomeScope | Virus Classifier",
    page_icon="🧬",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #0a0e17 0%, #0d1321 100%);
    }

    .hero {
        padding: 2.2rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #1a2332 0%, #131b2e 100%);
        border: 1px solid #2a3550;
        margin-bottom: 1.8rem;
        text-align: center;
    }
    .hero h1 {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4fd1c5, #7c9eff, #b794f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #8b95ab;
        font-size: 0.95rem;
        margin: 0;
    }
    .hero .badges { margin-top: 0.9rem; }
    .badge {
        display: inline-block;
        background: #1e293f;
        color: #7c9eff;
        border: 1px solid #2a3a5c;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        margin: 2px 4px;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #131b2e !important;
        border: 1px solid #2a3550 !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.85rem !important;
    }

    div[data-testid="stFileUploader"] {
        background-color: #131b2e;
        border: 1px dashed #2a3550;
        border-radius: 10px;
        padding: 0.8rem;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #131b2e;
        border-radius: 8px 8px 0 0;
        color: #8b95ab;
        border: 1px solid #2a3550;
        border-bottom: none;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e293f !important;
        color: #4fd1c5 !important;
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(90deg, #4fd1c5, #7c9eff);
        color: #0a0e17;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        width: 100%;
        transition: 0.2s;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(79, 209, 197, 0.25);
    }

    .result-card {
        background: linear-gradient(135deg, #132a24 0%, #131b2e 100%);
        border: 1px solid #2d5a4f;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .result-card .virus-name {
        font-size: 1.8rem;
        font-weight: 700;
        color: #4fd1c5;
        margin: 0.3rem 0;
    }
    .result-card .confidence {
        font-family: 'JetBrains Mono', monospace;
        color: #8b95ab;
        font-size: 0.9rem;
    }

    .metric-box {
        background: #131b2e;
        border: 1px solid #2a3550;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .metric-box .label { color: #8b95ab; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; }
    .metric-box .value { color: #e2e8f0; font-size: 1.3rem; font-weight: 600; }

    section[data-testid="stSidebar"] {
        background: #0d1321;
        border-right: 1px solid #1e293f;
    }

    hr { border-color: #1e293f !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Virus metadata
# ---------------------------------------------------------------
VIRUS_META = {
    "influenza":   {"icon": "🤧", "color": "#f6ad55", "full_name": "Influenza A Virus"},
    "coronavirus": {"icon": "🦠", "color": "#fc8181", "full_name": "SARS-CoV-2 (Coronavirus)"},
    "hiv":         {"icon": "🧬", "color": "#b794f6", "full_name": "Human Immunodeficiency Virus"},
    "ebola":       {"icon": "🩸", "color": "#f56565", "full_name": "Zaire Ebolavirus"},
    "rhinovirus":  {"icon": "🤒", "color": "#4fd1c5", "full_name": "Human Rhinovirus"},
}

# ---------------------------------------------------------------
# Model load
# ---------------------------------------------------------------
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("models/virus_cnn_model.keras")
    with open("data/label_map.json") as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}
    return model, idx_to_label

model, idx_to_label = load_model_and_labels()

# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧬 GenomeScope")
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. The sequence is split into overlapping chunks\n"
        "2. Each chunk is converted into a 2D fractal image using **Chaos Game Representation**\n"
        "3. A CNN classifies each image\n"
        "4. Predictions across all chunks are averaged for the final result"
    )
    st.markdown("---")
    st.markdown("**Model**")
    st.markdown("Lightweight CNN · 126K params\n\n97% test accuracy")
    st.markdown("---")
    st.markdown("**Classes**")
    for key, meta in VIRUS_META.items():
        st.markdown(f"{meta['icon']} {meta['full_name']}")

# ---------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🧬 GenomeScope</h1>
    <p>Virus genome classification using Chaos Game Representation + CNN</p>
    <div class="badges">
        <span class="badge">TensorFlow</span>
        <span class="badge">Chaos Game Representation</span>
        <span class="badge">5-Class CNN</span>
        <span class="badge">97% Accuracy</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Input section
# ---------------------------------------------------------------
tab1, tab2 = st.tabs(["📋  Paste Sequence", "📁  Upload FASTA"])

sequence = None

with tab1:
    pasted_text = st.text_area(
        "DNA sequence (A, T, G, C):",
        height=150,
        placeholder="ATGCGATCGTAGCTAGCTAGCTAGCTAGCTAGCTAGC...",
        label_visibility="collapsed"
    )
    if pasted_text.strip():
        sequence = pasted_text.strip().upper()

with tab2:
    uploaded_file = st.file_uploader(
        "Upload a FASTA file", type=["fasta", "fa", "txt"], label_visibility="collapsed"
    )
    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8")
        lines = content.strip().split("\n")
        seq_lines = [line.strip() for line in lines if not line.startswith(">")]
        sequence = "".join(seq_lines).upper()

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------
if sequence:
    valid_chars = set("ATGC")
    cleaned_sequence = "".join([c for c in sequence if c in valid_chars])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="label">SEQUENCE LENGTH</div>
            <div class="value">{len(cleaned_sequence):,} bp</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        est_chunks = max(1, len(cleaned_sequence) // 500)
        st.markdown(f"""
        <div class="metric-box">
            <div class="label">EST. CHUNKS</div>
            <div class="value">{est_chunks}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if len(cleaned_sequence) < 500:
        st.warning("⚠️ Sequence too short. At least 500 bases are needed for a reliable prediction.")
    else:
        if st.button("🔍  Predict Virus Family"):
            with st.spinner("Analyzing genome..."):
                chunks = chunk_sequence(cleaned_sequence, chunk_size=500, overlap=0)

                all_predictions = []
                for chunk in chunks:
                    cgr_image = chaos_game_representation(chunk, resolution=64)
                    cgr_image = cgr_image.reshape(1, 64, 64, 1).astype("float32")
                    pred_probs = model.predict(cgr_image, verbose=0)[0]
                    all_predictions.append(pred_probs)

                avg_probs = np.mean(all_predictions, axis=0)
                predicted_idx = np.argmax(avg_probs)
                predicted_label = idx_to_label[predicted_idx]
                confidence = avg_probs[predicted_idx] * 100
                meta = VIRUS_META[predicted_label]

            st.markdown(f"""
            <div class="result-card">
                <div style="font-size:2.2rem;">{meta['icon']}</div>
                <div class="virus-name">{meta['full_name']}</div>
                <div class="confidence">Confidence: {confidence:.1f}%  ·  {len(chunks)} chunks analyzed</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("##### Probability Breakdown")
            for idx, label in idx_to_label.items():
                m = VIRUS_META[label]
                st.markdown(f"**{m['icon']} {m['full_name']}**")
                st.progress(float(avg_probs[idx]), text=f"{avg_probs[idx]*100:.1f}%")
else:
    st.info("👆 Paste a sequence or upload a FASTA file to get started.")