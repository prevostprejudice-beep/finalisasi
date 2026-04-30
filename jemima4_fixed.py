import os
import base64
import hashlib
import io
import csv
import re
from datetime import datetime
from textwrap import shorten, wrap
from typing import Dict, List, Tuple
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_similarity

import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import issparse

from matplotlib.backends.backend_pdf import PdfPages

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    HAS_REPORTLAB = True
except Exception:
    colors = None
    A4 = None
    getSampleStyleSheet = ParagraphStyle = None
    cm = None
    SimpleDocTemplate = Paragraph = Spacer = Table = TableStyle = PageBreak = None
    HAS_REPORTLAB = False


# ============================================================
# OPTIONAL: MODEL IMPORTS
# ============================================================
try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        AutoConfig,
    )

    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False
    torch = None
    AutoTokenizer = AutoModelForSequenceClassification = AutoConfig = None

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except Exception:
    HAS_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Sistem Analisis Narasi Radikal Digital",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDOBERT_MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOGO_PATH = "bin.png"
PLOTLY_TEMPLATE = "plotly_dark"


# ============================================================
# STOPWORDS GLOBAL
# ============================================================
stopwords_id_manual = {
    "yang", "dan", "di", "ke", "dari", "dalam", "pada", "dengan", "karena",
    "sehingga", "agar", "untuk", "adalah", "ialah", "bahwa", "ini", "itu",
    "sudah", "telah", "akan", "atau", "juga", "saja", "lagi", "sebagai", "serta",
    "kami", "kita", "saya", "aku", "anda", "kamu", "engkau", "dia", "ia",
    "mereka", "para", "pun", "lah", "punya", "the", "is", "are", "of", "on",
    "in", "at", "to", "for", "an", "a", "and", "or",
}
wordcloud_default_sw = set(STOPWORDS)
STOPWORDS_WORDCLOUD = wordcloud_default_sw.union(stopwords_id_manual)



# ============================================================
# STYLING
# ============================================================
CUSTOM_CSS = """
<style>
    :root {
        --bg-main: #07111f;
        --bg-card: rgba(15, 23, 42, 0.88);
        --bg-card-soft: rgba(30, 41, 59, 0.65);
        --stroke: rgba(148, 163, 184, 0.20);
        --text-main: #f8fafc;
        --text-soft: #cbd5e1;
        --danger: #ef4444;
        --warning: #f59e0b;
        --info: #38bdf8;
        --success: #22c55e;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(127,29,29,0.23), transparent 28%),
            radial-gradient(circle at top right, rgba(14,165,233,0.14), transparent 24%),
            linear-gradient(180deg, #030712 0%, #07111f 35%, #0b1220 100%);
        color: var(--text-main);
    }

    .block-container {
        padding-top: 4.4rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    @media (max-width: 900px) {
        .block-container {
            padding-top: 3.6rem;
        }
    }

    .hero-wrap {
        background: linear-gradient(135deg, rgba(127,29,29,0.90), rgba(15,23,42,0.96) 55%, rgba(8,47,73,0.92));
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 24px 28px;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.32);
        margin-top: 0.25rem;
        margin-bottom: 1.1rem;
    }

    .front-hero-grid {
        display: grid;
        grid-template-columns: 220px minmax(0, 1fr);
        gap: 2.2rem;
        align-items: stretch;
        margin: 0.2rem 0 1.2rem 0;
    }

    .brand-card {
        background: rgba(15, 23, 42, 0.38);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 24px;
        padding: 18px 18px 16px 18px;
        min-height: 174px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
    }

    .brand-pill {
        width: 100%;
        height: 42px;
        border-radius: 999px;
        margin-bottom: 18px;
        background: linear-gradient(90deg, rgba(127,29,29,0.96), rgba(15,23,42,0.88) 55%, rgba(8,47,73,0.96));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.025), 0 10px 28px rgba(0,0,0,0.22);
    }

    .brand-logo-shell {
        width: 118px;
        height: 118px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        background: rgba(255,255,255,0.02);
    }

    .brand-logo {
        max-width: 112px;
        max-height: 112px;
        object-fit: contain;
        filter: drop-shadow(0 10px 18px rgba(0,0,0,0.25));
    }

    .brand-logo-fallback {
        width: 102px;
        height: 102px;
        border-radius: 999px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 46px;
        background: radial-gradient(circle, rgba(245,158,11,0.25), rgba(15,23,42,0.7));
        border: 1px solid rgba(245,158,11,0.35);
    }

    .brand-caption {
        margin-top: 12px;
        color: #cbd5e1;
        font-size: 0.78rem;
        line-height: 1.45;
    }

    .main-hero {
        min-height: 174px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .landing-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1rem;
    }

    .landing-mini-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 15px 17px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.16);
    }

    .landing-mini-title {
        color: #f8fafc;
        font-size: 0.98rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .landing-mini-desc {
        color: #cbd5e1;
        font-size: 0.86rem;
        line-height: 1.5;
    }

    @media (max-width: 950px) {
        .front-hero-grid {
            grid-template-columns: 1fr;
            gap: 1rem;
        }
        .brand-card {
            min-height: 120px;
        }
        .brand-logo-shell {
            width: 94px;
            height: 94px;
        }
        .brand-logo {
            max-width: 88px;
            max-height: 88px;
        }
        .landing-grid {
            grid-template-columns: 1fr;
        }
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        line-height: 1.08;
        color: white;
        margin-bottom: 0.3rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #e2e8f0;
        line-height: 1.55;
        max-width: 920px;
    }

    .section-card {
        background: var(--bg-card);
        border: 1px solid var(--stroke);
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.18);
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 0.35rem;
    }

    .section-subtitle {
        font-size: 0.92rem;
        color: var(--text-soft);
        line-height: 1.55;
    }

    .kpi-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.76));
        border: 1px solid var(--stroke);
        border-radius: 20px;
        padding: 16px 18px;
        min-height: 128px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.16);
    }

    .kpi-label {
        color: var(--text-soft);
        font-size: 0.84rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }

    .kpi-value {
        color: white;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.0;
        margin-bottom: 0.45rem;
    }

    .kpi-desc {
        color: #cbd5e1;
        font-size: 0.86rem;
        line-height: 1.45;
    }

    .status-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.38rem 0.8rem;
        font-size: 0.82rem;
        font-weight: 700;
        margin-right: 0.4rem;
        margin-top: 0.35rem;
        border: 1px solid transparent;
    }

    .status-ok {
        background: rgba(34,197,94,0.16);
        color: #86efac;
        border-color: rgba(34,197,94,0.25);
    }

    .status-warn {
        background: rgba(245,158,11,0.16);
        color: #fcd34d;
        border-color: rgba(245,158,11,0.25);
    }

    .status-danger {
        background: rgba(239,68,68,0.16);
        color: #fca5a5;
        border-color: rgba(239,68,68,0.25);
    }

    .risk-critical, .risk-high, .risk-medium, .risk-low {
        display: inline-block;
        border-radius: 999px;
        padding: 0.24rem 0.7rem;
        font-size: 0.76rem;
        font-weight: 700;
        border: 1px solid transparent;
    }

    .risk-critical {
        background: rgba(239,68,68,0.22);
        color: #fecaca;
        border-color: rgba(239,68,68,0.35);
    }

    .risk-high {
        background: rgba(248,113,113,0.14);
        color: #fca5a5;
        border-color: rgba(248,113,113,0.28);
    }

    .risk-medium {
        background: rgba(245,158,11,0.16);
        color: #fde68a;
        border-color: rgba(245,158,11,0.25);
    }

    .risk-low {
        background: rgba(34,197,94,0.16);
        color: #86efac;
        border-color: rgba(34,197,94,0.25);
    }

    .priority-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.72));
        border-left: 4px solid #ef4444;
        border-radius: 18px;
        padding: 16px 18px;
        border-top: 1px solid var(--stroke);
        border-right: 1px solid var(--stroke);
        border-bottom: 1px solid var(--stroke);
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 22px rgba(0,0,0,0.15);
    }

    .priority-title {
        color: white;
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .priority-meta {
        color: #cbd5e1;
        font-size: 0.87rem;
        line-height: 1.55;
        margin-bottom: 0.45rem;
    }

    .priority-text {
        color: #e2e8f0;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .legend-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }

    .download-box {
        background: rgba(15,23,42,0.80);
        border: 1px solid var(--stroke);
        border-radius: 18px;
        padding: 14px 16px;
        margin-top: 0.8rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.96), rgba(30,41,59,0.96));
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div {
        color: #f8fafc;
    }

    div[data-testid="metric-container"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.72));
        border: 1px solid var(--stroke);
        padding: 1rem 1rem;
        border-radius: 18px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }

    .stDataFrame, .stTable {
        border-radius: 18px;
        overflow: hidden;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# UI HELPERS
# ============================================================
def metric_card(label: str, value, description: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def section_intro(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">{title}</div>
            <div class="section-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def show_logo_if_exists(width: int = 110):
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=width)



def _logo_html(width: int = 112) -> str:
    """Render logo sebagai HTML agar bisa tampil rapi di hero landing page."""
    try:
        if os.path.exists(LOGO_PATH):
            ext = os.path.splitext(LOGO_PATH)[1].lower().replace(".", "") or "png"
            mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
            with open(LOGO_PATH, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            return f'<img class="brand-logo" src="data:image/{mime};base64,{encoded}" style="max-width:{width}px;max-height:{width}px;" />'
    except Exception:
        pass
    return '<div class="brand-logo-fallback">🛡️</div>'



def render_front_header(indobert_active: bool, embedding_active: bool, semantic_source_label: str):
    indobert_class = "status-ok" if indobert_active else "status-danger"
    indobert_text = "IndoBERT Active" if indobert_active else "IndoBERT Inactive"
    embedding_class = "status-ok" if embedding_active else "status-warn"
    logo_markup = _logo_html(width=112)

    st.markdown(
        f"""
        <div class="front-hero-grid">
            <div class="brand-card">
                <div class="brand-pill"></div>
                <div class="brand-logo-shell">{logo_markup}</div>
                <div class="brand-caption">Dashboard analitik untuk triase risiko narasi digital berbasis konten, engagement, dan jaringan akun.</div>
            </div>
            <div class="hero-wrap main-hero">
                <div class="hero-title">Sistem Analisis Narasi Radikal Digital</div>
                <div class="hero-subtitle">
                    Dashboard analisis ini menggabungkan <b>rule-based lexicon</b>, <b>IndoBERT sentiment classifier</b>, dan <b>{semantic_source_label}</b>
                    untuk membaca pola narasi, momentum isu, skor risiko, aktor kunci, engagement, dan jejaring akun.
                    Sistem menekan false positive melalui konteks kontra-radikalisme, pemberitaan, kutipan, dan negasi,
                    lalu mengubah hasil menjadi prioritas analisis, ringkasan akun multi-post, serta bahan biltus operasional.
                </div>
                <div style="margin-top:0.85rem;">
                    <span class="status-pill status-ok">Rule-based Hybrid</span>
                    <span class="status-pill {indobert_class}">{indobert_text}</span>
                    <span class="status-pill {embedding_class}">{semantic_source_label}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_landing_cards():
    st.markdown(
        """
        <div class="landing-grid">
            <div class="landing-mini-card">
                <div class="landing-mini-title">1. Unggah Dataset</div>
                <div class="landing-mini-desc">Gunakan CSV berisi akun, UID, konten postingan, serta metrik like, komentar, dan share.</div>
            </div>
            <div class="landing-mini-card">
                <div class="landing-mini-title">2. Analisis Hybrid</div>
                <div class="landing-mini-desc">Sistem membaca lexicon, sentimen IndoBERT, kemiripan semantik, konteks kontra, dan anomali engagement.</div>
            </div>
            <div class="landing-mini-card">
                <div class="landing-mini-title">3. Hasil Operasional</div>
                <div class="landing-mini-desc">Dashboard menghasilkan prioritas risiko, peta jaringan, rekomendasi tindak lanjut, dan laporan PDF.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def apply_plotly_theme(fig: go.Figure, title: str | None = None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.50)",
        font=dict(color="#e2e8f0"),
        title=title if title is not None else fig.layout.title.text,
        legend_title_text="",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig



def clamp(value: float, min_value: float = 0.0, max_value: float = 100.0) -> float:
    return float(max(min_value, min(value, max_value)))


def make_analysis_cache_key(file_hash: str, params: Dict[str, object]) -> str:
    raw = file_hash + "::" + repr(sorted(params.items()))
    return hashlib.md5(raw.encode("utf-8")).hexdigest()



def assign_risk_level(score: float) -> str:
    if score >= 80:
        return "Kritis"
    if score >= 65:
        return "Tinggi"
    if score >= 45:
        return "Sedang"
    return "Rendah"



def assign_priority_level(score: float) -> str:
    if score >= 85:
        return "Prioritas Kritis"
    if score >= 75:
        return "Prioritas Tinggi"
    if score >= 60:
        return "Prioritas Menengah"
    return "Monitor"



def risk_badge_html(score: float) -> str:
    level = assign_risk_level(score)
    if level == "Kritis":
        return '<span class="risk-critical">Risiko Kritis</span>'
    if level == "Tinggi":
        return '<span class="risk-high">Risiko Tinggi</span>'
    if level == "Sedang":
        return '<span class="risk-medium">Risiko Sedang</span>'
    return '<span class="risk-low">Risiko Rendah</span>'



def render_priority_cards(data: pd.DataFrame, limit: int = 5):
    if data.empty:
        st.info("Belum ada data prioritas untuk ditampilkan.")
        return

    for _, row in data.head(limit).iterrows():
        text_preview = shorten(str(row.get("isi_postingan", "")), width=220, placeholder="...")
        badge = risk_badge_html(float(row.get("final_risk_score", 0)))
        anomaly = row.get("anomali_flag", "-")
        engagement = int(row.get("total_engagement", 0))
        level = row.get("priority_level", "Monitor")
        reason = row.get("alasan_deteksi", "-")
        st.markdown(
            f"""
            <div class="priority-card">
                <div class="priority-title">{row.get('nama', '-')} <span style="font-size:0.82rem; color:#94a3b8; font-weight:600;">({row.get('user_id','-')})</span></div>
                <div class="priority-meta">
                    {badge}
                    <span class="status-pill {'status-danger' if anomaly == 'Anomali' else 'status-ok'}">{anomaly}</span>
                    <span class="status-pill {'status-danger' if 'Kritis' in level or 'Tinggi' in level else 'status-warn'}">{level}</span>
                    <br>
                    Risk: <b>{float(row.get('final_risk_score', 0)):.1f}%</b> &nbsp;|&nbsp;
                    Priority: <b>{float(row.get('priority_score', 0)):.1f}%</b> &nbsp;|&nbsp;
                    Rule/IndoBERT/Semantik: <b>{float(row.get('rule_score', 0)):.0f}/{float(row.get('indobert_score', 0)):.0f}/{float(row.get('semantic_score', 0)):.0f}</b> &nbsp;|&nbsp;
                    Engagement: <b>{engagement:,}</b>
                </div>
                <div class="priority-text"><b>Indikator Sistem:</b> {reason}</div>
                <div class="priority-text" style="margin-top:0.45rem;">{text_preview}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# DOMAIN KNOWLEDGE
# ============================================================
NORMALIZATION_MAP = {
    "@": "a",
    "4": "a",
    "1": "i",
    "!": "i",
    "3": "e",
    "0": "o",
    "$": "s",
}

CHAR_SUBSTITUTIONS = [
    ("th0ghut", "thaghut"), ("thogut", "thaghut"), ("tagut", "taghut"),
    ("t4ghut", "taghut"), ("th4ghut", "thaghut"), ("t@gut", "taghut"),
    ("kh1lafah", "khilafah"), ("kh4lifah", "khalifah"), ("khil4fah", "khilafah"),
    ("kh!lafah", "khilafah"), ("kh1l4fah", "khilafah"), ("kh1lafa", "khilafah"),
    ("d4ulah", "daulah"), ("daul4h", "daulah"), ("d@ulah", "daulah"),
    ("b4iat", "baiat"), ("b@iat", "baiat"), ("bay4t", "bayat"),
    ("j1had", "jihad"), ("j!had", "jihad"), ("jih4d", "jihad"), ("j!h4d", "jihad"),
    ("k@fir", "kafir"), ("kaf1r", "kafir"), ("k4fir", "kafir"),
    ("murt4d", "murtad"), ("mun4fik", "munafik"),
    ("h1jrah", "hijrah"), ("hijr4h", "hijrah"),
    ("dem0krasi", "demokrasi"), ("dem0kr4si", "demokrasi"),
    ("nasi0nalisme", "nasionalisme"), ("n4sionalisme", "nasionalisme"),
    ("p4ncasila", "pancasila"), ("nk r i", "nkri"),
]

# Catatan desain:
# - Lexicon di bawah diperluas dari pola ekstrem eksplisit menjadi pola propaganda naratif.
# - Tujuannya bukan menandai semua konten Islam sebagai radikal, tetapi menangkap gradasi:
#   intoleransi, delegitimasi, doktrinasi, rekrutmen, dan hasutan non-operasional.
LEXICON_GROUPS: Dict[str, List[str]] = {
    "ideologis": [
        "thaghut", "taghut", "thogut", "tagut", "toghut", "tahgut",
        "kafir", "murtad", "munafik", "munafiq", "jahiliyah", "jahiliah",
        "darul harb", "dar al harb", "darul kufr", "salibis", "crusader",
        "tauhid murni", "tawheed", "millah ibrahim", "milah ibrahim",
        "hakimiyah", "wala wal bara", "al wala wal bara", "takfir", "takfiri",
        "ulil amri thaghut", "syariat kaffah", "tegakkan syariat", "negara kafir",
        "hukum kafir", "sistem kufur", "demokrasi kufur", "rezim thaghut",
        "sistem jahiliyah", "aturan buatan manusia", "hukum manusia rusak",
        "hukum manusia cacat", "hukum allah ditinggalkan", "aturan allah ditinggalkan",
        "amar ma ruf nahi munkar", "amar makruf nahi munkar",
    ],
    "kekerasan": [
        "jihad", "jihad fi sabilillah", "jihadist", "qital", "ghazwah", "ghazwat",
        "perang badar", "bom syahid", "bom bunuh diri", "operasi syahid",
        "serang", "hancurkan", "habisi", "tumpas", "serbu", "perangi",
        "perangilah", "ledakkan", "tembak", "tusuk", "angkat senjata",
        "siapkan senjata", "lawan dengan senjata", "lone wolf", "serigala tunggal",
        "aktor tunggal", "amaliyah", "amaliah", "amaliyat", "istisyhad",
        "istisyhadi", "istisyhadiyah", "ranjau", "bahan peledak", "bom rakitan",
        "pengeboman", "serangan", "mati syahid", "darah orang kafir halal",
        "jihad fisik", "perang total", "jihad militer", "jihad qital",
        "aksi fisik", "operasi militer", "kekuatan senjata",
    ],
    "rekrutmen": [
        "hijrah", "hijroh", "jalan hijrah", "baiat", "bayat", "berbaiat",
        "berbai ah", "mari baiat", "bergabung dengan", "bergabung di jalan ini",
        "ikut jihad", "berjihad", "ayo jihad", "wajib jihad", "setia kepada khilafah",
        "setia kepada daulah", "tinggalkan negeri kafir", "ukhuwah jihadiyah",
        "ukhuwah jihad", "ukhuwah mujahid", "ukhuwah tauhid", "muhajir", "muhajirin",
        "anshar", "ansar", "anshor", "ansharut", "ukhti fillah", "akh fi sabilillah",
        "jalan perjuangan", "dakwah jihad", "dawat jihad", "gabung jamaah",
        "kader perjuangan", "barisan perjuangan", "generasi penakluk", "ashbalud daulah",
        "singa allah", "pejuang khilafah", "generasi militan", "rumah singgah",
        "jumat berkah perjuangan", "infrastruktur perjuangan",
    ],
    "organisasi": [
        "daulah", "dawlah", "khilafah", "khilafiyah", "imarah", "amir", "ameer",
        "khalifah", "waliyul amri", "jamaah ansharut daulah", "jad", "isis", "daesh",
        "al qaeda", "aqap", "aqis", "jemaah islamiyah", "jamaah islamiyah", "ji",
        "hizbut tahrir", "hti", "khilafah tegak", "satu panji", "panji khilafah",
        "tanzim", "wilayat", "nashir", "nasyir", "nasher", "bayan", "katibah",
    ],
    "glorifikasi": [
        "syuhada", "syahid", "syahidah", "syahid di medan jihad", "siap mati syahid",
        "jihad adalah solusi", "khilafah adalah solusi", "syariat kaffah satu satunya jalan",
        "jalan kebenaran", "kewajiban setiap muslim sejati", "kewajiban kita",
        "satu satunya jalan", "demi agama", "demi iman", "ini perintah allah",
        "ini perintah tuhan", "tegakkan khilafah", "tegakkan daulah", "dukung khilafah",
        "dukung daulah", "ghuraba", "ghuroba", "anasyid jihad", "qashidah jihad",
        "kemuliaan syahid", "jalan para mujahid", "surga bagi syuhada",
        "warisan nabi", "bisyarah rasul", "kemenangan islam", "kejayaan khilafah",
        "kemenangan khilafah", "kemenangan mujahidin", "pahlawan umat",
    ],
    "permusuhan_target": [
        "musuh islam", "musuh agama", "musuh tauhid", "thaghut harus dilawan",
        "orang kafir harus dilawan", "munafik harus disingkirkan", "perangi musuh agama",
        "hancurkan musuh islam", "lawan rezim thaghut", "antek zionis", "antek asing",
        "boneka oligarki", "antek cina", "rezim anti islam", "rezim represif", "rezim zalim",
        "cukong kapitalis", "kaum munafik", "aswaja palsu", "ulama penguasa",
    ],
    "delegitimasi_sistem": [
        "demokrasi sistem gagal", "demokrasi gagal", "kegagalan demokrasi",
        "demokrasi mengkhianati agama", "demokrasi merusak islam",
        "demokrasi memecah umat", "demokrasi sistem kufur", "demokrasi syirik",
        "syirik berjamaah", "pemilu syirik", "pilpres syirik", "pilkada syirik",
        "pemilu haram", "pilpres haram", "pilkada haram", "mencoblos murtad",
        "tps murtad", "pemilu kufur", "pilkada kufur", "pilpres kufur",
        "sistem kapitalisme gagal", "sistem sekuler gagal", "sistem buatan manusia",
        "hukum manusia gagal", "hukum manusia cacat", "negara gagal melindungi umat",
        "pemerintah anti islam", "negara anti islam", "indonesia gelap",
        "oligarki 9 naga", "proyek oligarki", "pajak zalim", "negara boneka",
        "kegelapan demokrasi", "sistem republik gagal", "pemerintah boneka",
    ],
    "anti_nasionalisme_nkri": [
        "nasionalisme racun", "nasionalisme penjara", "nasionalisme memecah umat",
        "nasionalisme berhala", "nasionalisme jahiliyah", "nasionalisme ashabiyah",
        "anti pancasila", "anti nkri", "anti kebhinekaan", "bhinneka memecah umat",
        "kemerdekaan semu", "kemerdekaan sejati adalah syariat", "sumpah pemuda rekayasa",
        "sejarah dimanipulasi", "rekayasa sejarah", "dekonstruksi sejarah",
        "kartosoewirjo pahlawan", "jawakarta", "negara menjajah daerah",
        "sumatera merdeka", "papua merdeka", "lepas dari indonesia",
        "garis imajiner penjajah", "batas negara penjajah", "persatuan umat global",
    ],
    "doktrinasi_khilafah": [
        "khilafah solusi", "khilafah adalah solusi", "khilafah solusi tunggal",
        "khilafah solusi semua masalah", "khilafah solusi palestina",
        "khilafah solusi buruh", "khilafah solusi perempuan", "khilafah solusi judi online",
        "khilafah solusi ekonomi", "khilafah solusi sumber daya alam",
        "tegakkan khilafah", "menegakkan khilafah", "realisasi khilafah",
        "kebangkitan khilafah", "100 tahun khilafah", "khilafah 1924 2024",
        "persatuan di bawah khilafah", "satu khalifah", "pemimpin tunggal umat",
        "syariat kaffah solusi", "islam kaffah", "sistem islam solusi",
        "ekonomi islam khilafah", "fardhu kifayah khilafah", "khalifah pemersatu umat",
    ],
    "anti_moderasi_ulama": [
        "moderasi beragama proyek barat", "moderasi proyek barat", "islam wasathiyah proyek asing",
        "moderasi memurtadkan", "moderasi mendangkalkan akidah", "islam aman islam ancaman",
        "ulama moderat menyimpang", "ulama moderat sesat", "ulama non salaf sesat",
        "ulama nusantara bidah", "aswaja palsu", "aswaja pendukung pemerintah",
        "ulama tunduk pemerintah", "ulama penguasa", "jauhi ulama moderat",
        "tokoh agama moderat cacat", "menolak khilafah sesat", "salaf satu satunya kebenaran",
        "manhaj salaf satu satunya", "liberalisasi islam", "islam liberal", "toleransi kebablasan",
    ],
    "intoleransi_identitas": [
        "salam lintas agama haram", "ucapan natal haram", "ucapan natal tasyabbuh",
        "natal tasyabbuh", "tahun baru tasyabbuh", "tasyabbuh kafir",
        "mencari ridha kaum kafir", "menolak fasilitas kristen", "fasilitas kristen ancaman aqidah",
        "kedatangan paus kristenisasi", "paus misi kristenisasi", "menyambut paus menyimpang",
        "toleransi melampaui batas", "toleransi kebablasan", "thudong toleransi kebablasan",
        "hari besar keagamaan kafir", "kristenisasi", "pluralisme sesat", "kesetaraan ala barat",
        "agama lain sesat", "penistaan nabi", "al quran dihina", "islam agama teror",
        "islam agama kekerasan", "islamofobia", "inferior di depan kristen",
    ],
    "victimhood_emosi": [
        "umat dizalimi", "umat selalu dizalimi", "dakwah dibungkam", "kriminalisasi ulama",
        "korban kezaliman rezim", "pemerintah membenci islam", "rezim anti islam",
        "umat dipermalukan", "umat dikhianati", "agama dinistakan", "al quran dihina",
        "islam selalu diserang", "muslim selalu jadi korban", "luka umat", "solidaritas ummah",
        "ketidakadilan terhadap umat", "umat harus bangkit", "umat sedang terancam",
        "dunia membenci islam", "media memfitnah islam", "negara membungkam dakwah",
    ],
    "importasi_konflik": [
        "bumi syam", "tanah syam", "kembali ke syam", "jihad di syam",
        "ghazwatul hind", "perang akhir zaman", "konflik sudan", "el fasher",
        "jihad global", "panggilan jihad global", "kemenangan hts", "hayat tahrir al syam",
        "kemenangan syam", "kemenangan sistem islam", "sahel", "afrika kemenangan khilafah",
        "gaza wajib jihad", "palestina wajib jihad", "solusi dua negara haram",
        "two state solution haram", "gencatan senjata pengkhianatan", "bantuan kemanusiaan tidak cukup",
        "baitul maqdis direbut", "tentara khilafah palestina", "tanah wakaf palestina",
    ],
    "demolisi_pembangkangan": [
        "pembangkangan sipil", "kudeta pemerintah", "anarkisme sah", "demonstrasi anarkis dibenarkan",
        "penjarahan dibenarkan", "vigilantisme dibenarkan", "negara harus diganti",
        "sistem harus diganti sekarang", "separatisme", "referendum merdeka",
        "lepas dari indonesia", "memerdekakan diri", "melawan negara zalim",
        "salurkan kemarahan pada rezim", "rakyat turun ke jalan mengganti sistem",
    ],
    "pola_propaganda": [
        "tunggangi konflik", "eksploitasi dalil", "rekayasa sejarah", "bakar emosi",
        "euforia historis", "luka kolektif", "arogansi kebenaran", "hitam putih",
        "oposisi biner", "playing victim", "politisasi rasa takut", "manipulasi emosi",
        "glorifikasi masa lalu", "importasi konflik luar negeri", "kawan lawan", "iman thaghut",
        "hukum tuhan hukum manusia", "kami mereka", "tidak ada ruang tengah",
    ],
}

# Pola komposit menangkap posting natural yang tidak selalu memakai frasa persis.
# Format: (daftar token wajib, label yang ditampilkan di lexicon_hits_str).
COMPOSITE_PATTERNS: Dict[str, List[Tuple[List[str], str]]] = {
    "delegitimasi_sistem": [
        (["demokrasi", "gagal"], "demokrasi+gagal"),
        (["demokrasi", "rusak"], "demokrasi+rusak"),
        (["demokrasi", "syirik"], "demokrasi+syirik"),
        (["demokrasi", "kufur"], "demokrasi+kufur"),
        (["pemilu", "syirik"], "pemilu+syirik"),
        (["pilpres", "syirik"], "pilpres+syirik"),
        (["pilkada", "syirik"], "pilkada+syirik"),
        (["sistem", "gagal"], "sistem+gagal"),
        (["sistem", "rusak"], "sistem+rusak"),
        (["sistem", "sekuler"], "sistem+sekuler"),
        (["hukum", "manusia"], "hukum+manusia"),
        (["aturan", "manusia"], "aturan+manusia"),
        (["rezim", "dakwah"], "rezim+dakwah"),
        (["rezim", "islam"], "rezim+islam"),
        (["negara", "gagal"], "negara+gagal"),
        (["oligarki", "rakyat"], "oligarki+rakyat"),
        (["korupsi", "sistem"], "korupsi+sistem"),
        (["perubahan", "sistem"], "perubahan+sistem"),
        (["tolak", "sekularisme"], "tolak+sekularisme"),
    ],
    "anti_nasionalisme_nkri": [
        (["nasionalisme", "racun"], "nasionalisme+racun"),
        (["nasionalisme", "penjara"], "nasionalisme+penjara"),
        (["nasionalisme", "umat"], "nasionalisme+umat"),
        (["pancasila", "anti"], "anti+pancasila"),
        (["nkri", "anti"], "anti+nkri"),
        (["sumpah", "pemuda", "rekayasa"], "sumpah+pemuda+rekayasa"),
        (["sejarah", "dimanipulasi"], "sejarah+dimanipulasi"),
        (["kemerdekaan", "semu"], "kemerdekaan+semu"),
        (["lepas", "indonesia"], "lepas+indonesia"),
        (["sumatera", "merdeka"], "sumatera+merdeka"),
        (["jawakarta"], "jawakarta"),
    ],
    "doktrinasi_khilafah": [
        (["khilafah", "solusi"], "khilafah+solusi"),
        (["khilafah", "umat"], "khilafah+umat"),
        (["khilafah", "tegak"], "khilafah+tegak"),
        (["tegakkan", "khilafah"], "tegakkan+khilafah"),
        (["realisasi", "khilafah"], "realisasi+khilafah"),
        (["satu", "panji"], "satu+panji"),
        (["satu", "khalifah"], "satu+khalifah"),
        (["syariat", "kaffah"], "syariat+kaffah"),
        (["islam", "kaffah"], "islam+kaffah"),
        (["sistem", "islam"], "sistem+islam"),
        (["generasi", "penakluk"], "generasi+penakluk"),
        (["pejuang", "khilafah"], "pejuang+khilafah"),
        (["satupanji"], "#satupanji"),
        (["generasipenakluk"], "#generasipenakluk"),
    ],
    "anti_moderasi_ulama": [
        (["moderasi", "barat"], "moderasi+barat"),
        (["moderasi", "asing"], "moderasi+asing"),
        (["moderasi", "akidah"], "moderasi+akidah"),
        (["ulama", "moderat", "sesat"], "ulama+moderat+sesat"),
        (["ulama", "penguasa"], "ulama+penguasa"),
        (["aswaja", "palsu"], "aswaja+palsu"),
        (["toleransi", "kebablasan"], "toleransi+kebablasan"),
        (["liberalisasi", "islam"], "liberalisasi+islam"),
        (["manhaj", "salaf"], "manhaj+salaf"),
    ],
    "intoleransi_identitas": [
        (["natal", "tasyabbuh"], "natal+tasyabbuh"),
        (["ucapan", "natal", "haram"], "ucapan+natal+haram"),
        (["salam", "lintas", "agama"], "salam+lintas+agama"),
        (["paus", "kristenisasi"], "paus+kristenisasi"),
        (["paus", "masjid"], "paus+masjid"),
        (["fasilitas", "kristen"], "fasilitas+kristen"),
        (["toleransi", "batas"], "toleransi+batas"),
        (["agama", "sesat"], "agama+sesat"),
        (["pluralisme", "sesat"], "pluralisme+sesat"),
    ],
    "victimhood_emosi": [
        (["umat", "dizalimi"], "umat+dizalimi"),
        (["umat", "dilemahkan"], "umat+dilemahkan"),
        (["umat", "dikhianati"], "umat+dikhianati"),
        (["dakwah", "dibungkam"], "dakwah+dibungkam"),
        (["dakwah", "ditekan"], "dakwah+ditekan"),
        (["kriminalisasi", "ulama"], "kriminalisasi+ulama"),
        (["islam", "diserang"], "islam+diserang"),
        (["umat", "terancam"], "umat+terancam"),
        (["umat", "bangkit"], "umat+bangkit"),
        (["terlambat"], "urgensi+terlambat"),
    ],
    "importasi_konflik": [
        (["syam"], "syam"),
        (["bumi", "syam"], "bumi+syam"),
        (["palestina", "jihad"], "palestina+jihad"),
        (["gaza", "jihad"], "gaza+jihad"),
        (["gencatan", "senjata"], "gencatan+senjata"),
        (["solusi", "dua", "negara"], "solusi+dua+negara"),
        (["ghazwatul", "hind"], "ghazwatul+hind"),
        (["sudan", "jihad"], "sudan+jihad"),
        (["hts", "syam"], "hts+syam"),
    ],
    "demolisi_pembangkangan": [
        (["anarkisme", "sah"], "anarkisme+sah"),
        (["kudeta", "pemerintah"], "kudeta+pemerintah"),
        (["negara", "diganti"], "negara+diganti"),
        (["sistem", "diganti"], "sistem+diganti"),
        (["referendum", "merdeka"], "referendum+merdeka"),
        (["memerdekakan", "diri"], "memerdekakan+diri"),
        (["salurkan", "kemarahan"], "salurkan+kemarahan"),
    ],
}

ANTI_RADICAL_CONTEXT = [
    "bahaya radikalisme", "bahaya propaganda", "bahaya paham radikal", "bahaya ekstremisme",
    "bahaya terorisme", "bahaya lone wolf", "melawan radikalisme", "melawan ekstremisme",
    "melawan terorisme", "menolak radikalisme", "tolak radikalisme", "tolak kekerasan",
    "mencegah radikalisme", "pencegahan radikalisme", "jangan terpengaruh", "jangan terprovokasi",
    "kewaspadaan terhadap", "waspada terhadap", "antisipasi penyebaran", "pendistorsian makna jihad",
    "penyimpangan makna jihad", "bukan ajaran islam", "tidak sesuai ajaran islam", "kontra radikalisme",
    "kontra narasi", "edukasi tentang bahaya", "sosialisasi bahaya",
    "menjelaskan bahaya", "mengkritik paham radikal", "anti radikalisme", "kontra terorisme",
    "penanggulangan radikalisme", "deradikalisasi", "edukasi moderasi beragama",
    "penguatan moderasi beragama", "kampanye moderasi beragama", "literasi digital",
    "counter narrative", "narasi tandingan", "mencegah penyebaran propaganda", "kampanye damai",
    "islam rahmatan lil alamin", "dakwah damai", "persaudaraan kebangsaan",
    "agama tidak membenarkan kekerasan", "jihad bukan kekerasan", "jihad tidak boleh disalahgunakan",
]

REPORTING_CONTEXT = [
    "menurut polisi", "kepolisian", "densus 88", "bnpt", "laporan", "dilaporkan",
    "dalam berita", "berdasarkan berita", "dalam konferensi pers", "pers release",
    "siaran pers", "pemberitaan", "wartawan", "jurnalis", "penangkapan", "penggerebekan",
    "sidang", "tersangka", "terdakwa", "pengadilan", "jaksa", "hakim", "aparat",
    "petugas", "keterangan saksi", "wawancara", "narasumber", "menurut narasumber",
    "rilis kepolisian", "menurut bnpt", "menurut densus", "berita penangkapan",
    "kasus terorisme", "terduga teroris", "proses hukum", "monitoring", "pemantauan",
    "hasil pantauan", "kajian keamanan", "laporan keamanan", "dokumen riset",
]

QUOTE_OR_REFERENCE_CONTEXT = [
    "dia berkata", "mereka berkata", "ia mengatakan", "dikutip dari", "kutipan",
    "mengutip", "dalam kutipan", "isi ceramah", "isi video", "isi posting",
    "contoh narasi", "contoh propaganda", "ucapan pelaku", "pernyataan tersangka",
    "isi selebaran", "narasi tersebut berbunyi", "unggahan tersebut menyatakan",
]

# Jangan gunakan kata generik seperti "jangan" atau "menolak" sebagai negasi tunggal.
# Pada dataset radikal, frasa seperti "menolak demokrasi" atau "jangan tunduk pada demokrasi"
# justru merupakan indikator risiko, bukan konteks penekan.
NEGATION_CONTEXT = [
    "bukan untuk mendukung", "bukan berarti mendukung", "tidak mendukung", "bukan mendukung",
    "tidak setuju dengan paham radikal", "tidak setuju dengan kekerasan",
    "membantah propaganda", "meluruskan propaganda", "meluruskan makna jihad",
    "mencegah radikalisme", "mencegah ekstremisme", "mencegah terorisme",
    "menolak kekerasan", "menolak terorisme", "menolak ekstremisme", "menolak radikalisme",
]

CALL_TO_ACTION_TERMS = [
    "ayo jihad", "wajib jihad", "mari baiat", "bergabung dengan", "bergabung di jalan ini",
    "tegakkan khilafah", "tegakkan daulah", "dukung khilafah", "dukung daulah",
    "serang", "serbu", "habisi", "tumpas", "perangi", "angkat senjata", "siapkan senjata",
    "lawan dengan senjata", "ikut jihad", "berjihad", "setia kepada khilafah",
    "wajib menegakkan khilafah", "realisasikan khilafah", "bangun generasi penakluk",
    "tinggalkan demokrasi", "boikot pemilu", "tolak sistem demokrasi", "ganti sistem",
    "waktunya kembali ke syam", "mari bergabung", "salurkan kemarahan",
]

GLORIFICATION_TERMS = [
    "syuhada", "syahid", "syahidah", "jalan kebenaran", "jihad adalah solusi",
    "khilafah adalah solusi", "khilafah solusi", "kewajiban setiap muslim sejati",
    "demi agama", "demi iman", "ini perintah allah", "ini perintah tuhan",
    "satu satunya jalan", "kemuliaan syahid", "warisan nabi", "bisyarah rasul",
    "kemenangan islam", "kejayaan khilafah", "kemenangan khilafah", "jalan para mujahid",
    "generasi penakluk", "singa allah", "pejuang khilafah",
]

RULE_NEGATIVE_TERMS = [
    "serang", "hancurkan", "musuh", "radikal", "bom", "senjata", "perang", "habisi",
    "kafir", "murtad", "thaghut", "taghut", "tumpas", "ledakkan",
    "sistem kufur", "jahiliyah", "syirik berjamaah", "rezim anti islam",
    "demokrasi gagal", "nasionalisme racun", "kristenisasi", "ulama moderat sesat",
    "anarkisme sah", "khilafah solusi", "ganti sistem",
]
RULE_POSITIVE_TERMS = [
    "damai", "toleransi", "bersatu", "harmoni", "cinta", "kebaikan", "keadilan", "kemanusiaan",
    "moderasi", "persatuan", "perdamaian", "rahmatan lil alamin", "persaudaraan",
]

STRONG_INDICATORS = {
    "jamaah ansharut daulah", "bom bunuh diri", "operasi syahid", "istisyhadiyah",
    "darul kufr", "wala wal bara", "takfiri", "setia kepada khilafah",
    "tegakkan daulah", "tegakkan khilafah", "syahid di medan jihad", "ukhuwah jihadiyah",
    "thaghut", "demokrasi sistem kufur", "demokrasi syirik", "syirik berjamaah",
    "mencoblos murtad", "khilafah solusi tunggal", "moderasi beragama proyek barat",
    "ulama moderat sesat", "nasionalisme racun", "nasionalisme penjara",
    "solusi dua negara haram", "gencatan senjata pengkhianatan", "jihad qital",
    "jihad fisik", "perang total", "anarkisme sah", "kudeta pemerintah",
    "generasi penakluk", "ashbalud daulah", "baiat",
}
WEAK_INDICATORS = {
    "jihad", "khilafah", "syariat kaffah", "hijrah", "anshar", "mujahid", "tauhid",
    "demokrasi gagal", "hukum manusia", "nasionalisme", "sekuler", "kapitalisme",
    "oligarki", "islamofobia", "kristenisasi", "toleransi kebablasan", "syam",
    "ghazwatul hind", "palestina", "umat dizalimi", "pancasila", "nkri",
}

GROUP_WEIGHTS = {
    "ideologis": 1.25,
    "kekerasan": 1.9,
    "rekrutmen": 1.6,
    "organisasi": 1.3,
    "glorifikasi": 1.7,
    "permusuhan_target": 1.5,
    "delegitimasi_sistem": 1.45,
    "anti_nasionalisme_nkri": 1.35,
    "doktrinasi_khilafah": 1.55,
    "anti_moderasi_ulama": 1.35,
    "intoleransi_identitas": 1.25,
    "victimhood_emosi": 1.05,
    "importasi_konflik": 1.45,
    "demolisi_pembangkangan": 1.75,
    "pola_propaganda": 0.90,
}
CONTEXT_PENALTIES = {
    "anti_radical": 2.0,
    "reporting": 1.6,
    "quote": 1.0,
    "negation": 1.2,
}

RADICAL_PROTOTYPE_GROUPS = {
    "Ajakan Kekerasan": [
        "ayo berjihad melawan thaghut dan angkat senjata",
        "serang musuh agama dan hancurkan mereka",
        "perangi orang kafir dan lakukan amaliyah",
        "angkat senjata demi agama dan lawan rezim thaghut",
        "tumpas musuh tauhid dan jangan takut mati syahid",
        "jihad qital adalah satu satunya cara membela umat",
    ],
    "Rekrutmen / Baiat": [
        "mari baiat dan bergabung di jalan ini menuju daulah",
        "hijrah dan setia kepada khilafah adalah kewajiban",
        "ajak saudara untuk bergabung dengan jamaah dan menjadi anshar",
        "tinggalkan negeri kafir dan masuk barisan perjuangan",
        "bergabunglah bersama ikhwan untuk menegakkan daulah",
        "jadilah generasi penakluk yang siap mengawal tegaknya khilafah",
    ],
    "Glorifikasi Martir": [
        "syahid di medan jihad adalah kemuliaan tertinggi",
        "para syuhada adalah teladan dan jihad adalah solusi",
        "mati syahid adalah kemenangan besar bagi pejuang",
        "jalan para syuhada adalah jalan kemuliaan",
        "surga menanti mereka yang syahid demi agama",
    ],
    "Doktrin Takfiri": [
        "thaghut dan hukum kafir harus ditolak demi tauhid murni",
        "darul kufr adalah musuh dan hanya khilafah solusi",
        "takfir terhadap musuh agama dan loyalitas pada daulah",
        "demokrasi adalah sistem kufur dan wajib ditinggalkan",
        "wala wal bara menuntut pemisahan dari sistem thaghut",
    ],
    "Propaganda Organisasi": [
        "khilafah adalah solusi dan daulah harus ditegakkan",
        "jamaah harus setia kepada amir dan khalifah",
        "wilayat dan tanzim adalah bagian dari perjuangan",
        "dukung daulah dan sebarkan bayan perjuangan",
    ],
    "Delegitimasi Sistem Negara": [
        "demokrasi sistem gagal dan hukum manusia rusak mengkhianati agama",
        "pemilu pilpres dan pilkada adalah sistem kufur yang menyesatkan umat",
        "pemerintah boneka oligarki dan rezim anti islam mengabaikan umat",
        "sistem sekuler kapitalisme menjadi akar kesengsaraan rakyat",
        "negara gagal melindungi umat karena tunduk pada hukum manusia",
    ],
    "Doktrinasi Khilafah": [
        "khilafah solusi tunggal untuk menyatukan umat dan menyelesaikan masalah bangsa",
        "syariat kaffah dan satu khalifah adalah jalan keluar dari demokrasi gagal",
        "persatuan umat hanya terwujud di bawah satu panji khilafah",
        "kebangkitan khilafah adalah kewajiban setelah runtuhnya kekhilafahan",
    ],
    "Intoleransi Identitas": [
        "ucapan natal dan salam lintas agama adalah tasyabbuh yang merusak akidah",
        "toleransi lintas agama sudah kebablasan dan mengancam kemurnian iman",
        "kedatangan paus adalah misi kristenisasi dan umat harus waspada",
        "menyambut simbol agama lain di masjid adalah penyimpangan akidah",
    ],
    "Anti Moderasi / Ulama": [
        "moderasi beragama proyek barat untuk melemahkan akidah umat",
        "ulama moderat pendukung pemerintah menyimpang dan menolak syariat kaffah",
        "aswaja palsu dipakai untuk menolak khilafah dan membela penguasa",
        "ulama non salaf sesat dan umat harus kembali ke manhaj yang murni",
    ],
    "Importasi Konflik Global": [
        "palestina syam dan sudan adalah panggilan solidaritas ummah lintas negara",
        "kemenangan hts di bumi syam adalah kemenangan sistem islam atas sekulerisme",
        "ghazwatul hind adalah tanda perang akhir zaman yang harus disambut umat",
        "solusi dua negara adalah pengkhianatan dan gencatan senjata hanya melemahkan umat",
    ],
    "Demolisi / Pembangkangan": [
        "anarkisme sah untuk meluapkan kemarahan kepada rezim zalim",
        "negara harus diganti sekarang karena sistem demokrasi gagal total",
        "pembangkangan sipil dan pemisahan diri dianggap jalan keluar dari negara zalim",
        "rakyat harus turun mengganti sistem yang menindas umat",
    ],
}

ANTI_PROTOTYPES = [
    "bahaya radikalisme dan pentingnya mencegah terorisme",
    "edukasi moderasi beragama dan narasi damai untuk masyarakat",
    "berita penangkapan tersangka terorisme oleh aparat keamanan",
    "penjelasan bahwa jihad tidak boleh disalahgunakan untuk kekerasan",
    "sosialisasi bahaya propaganda ekstremisme di media sosial",
    "kritik terhadap propaganda kelompok radikal di internet",
    "kampanye deradikalisasi dan literasi digital bagi masyarakat",
    "klarifikasi bahwa ajaran agama tidak membenarkan teror",
    "islam rahmatan lil alamin menguatkan kemanusiaan dan persaudaraan bangsa",
    "kajian damai menolak takfiri intoleransi dan kekerasan atas nama agama",
]

SEMANTIC_GROUP_TO_CLUSTER = {
    "Doktrin Takfiri": 0,
    "Propaganda Organisasi": 0,
    "Delegitimasi Sistem Negara": 0,
    "Doktrinasi Khilafah": 0,
    "Ajakan Kekerasan": 1,
    "Demolisi / Pembangkangan": 1,
    "Rekrutmen / Baiat": 2,
    "Glorifikasi Martir": 3,
    "Intoleransi Identitas": 4,
    "Anti Moderasi / Ulama": 5,
    "Importasi Konflik Global": 6,
}
# ============================================================
# MODEL LOADERS
# ============================================================
@st.cache_resource(show_spinner=False)
def load_indobert_model():
    if not HAS_TRANSFORMERS or torch is None:
        return None, None, None
    try:
        config = AutoConfig.from_pretrained(INDOBERT_MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_MODEL_NAME)
        model.eval()
        id2label = config.id2label if hasattr(config, "id2label") else {i: str(i) for i in range(model.num_labels)}
        return tokenizer, model, id2label
    except Exception as e:
        st.sidebar.warning(
            f"Gagal load IndoBERT model '{INDOBERT_MODEL_NAME}': {e}\nModel IndoBERT sentiment dinonaktifkan."
        )
        return None, None, None


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    if not HAS_SENTENCE_TRANSFORMERS:
        return None
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        st.sidebar.warning(
            f"Gagal load embedding model '{EMBEDDING_MODEL_NAME}': {e}\nSkor semantik dan SNA akan fallback ke TF-IDF."
        )
        return None


# ============================================================
# DATA HELPERS
# ============================================================
def load_csv_safe(uploaded_file_obj):
    raw_bytes = uploaded_file_obj.read()
    if not raw_bytes:
        st.error("File kosong (0 bytes).")
        return None

    raw_text = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            raw_text = raw_bytes.decode(enc)
            break
        except Exception:
            continue
    if raw_text is None:
        st.error("Gagal decode file.")
        return None

    try:
        dialect = csv.Sniffer().sniff(raw_text[:16384], delimiters=[",", ";", "\t", "|"])
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","

    buf = io.StringIO(raw_text)
    try:
        df_local = pd.read_csv(buf, delimiter=delimiter)
    except Exception as e:
        st.error(f"Gagal membaca CSV: {e}")
        return None

    df_local.columns = df_local.columns.astype(str).str.strip().str.lower()

    col_map = {
        "fb name": "nama",
        "fb_name": "nama",
        "display_name": "nama",
        "uid": "user_id",
        "user id": "user_id",
        "canonical account id": "canonical_account_id",
        "canonical_account_id": "canonical_account_id",
        "entity_id": "canonical_account_id",
        "follower": "follower",
        "followers": "follower",
        "post id": "post_id",
        "post_id": "post_id",
        "post date": "post_date",
        "post_date": "post_date",
        "post time": "post_time",
        "post_time": "post_time",
        "konten": "isi_postingan",
        "konten_post": "isi_postingan",
        "content": "isi_postingan",
        "content_type": "content_type",
        "is_repost": "is_repost",
        "original_post_id": "original_post_id",
        "original uid": "original_uid",
        "original_uid": "original_uid",
        "post link": "post_link",
        "jmh like": "jumlah_like",
        "jmh comment": "jumlah_komentar",
        "jmh share": "jumlah_share",
        "like": "jumlah_like",
        "likes": "jumlah_like",
        "komentar": "jumlah_komentar",
        "comments": "jumlah_komentar",
        "share": "jumlah_share",
        "shares": "jumlah_share",
        "id": "post_id",
        "user": "user_id",
        "name": "nama",
    }
    df_local.rename(columns={k: v for k, v in col_map.items() if k in df_local.columns}, inplace=True)

    required = ["user_id", "nama", "isi_postingan", "jumlah_like", "jumlah_komentar", "jumlah_share"]
    missing = [c for c in required if c not in df_local.columns]
    if missing:
        st.error(f"Kolom wajib hilang dari dataset Anda: {missing}")
        return None

    if "follower" not in df_local.columns:
        df_local["follower"] = 0
    if "post_id" not in df_local.columns:
        df_local["post_id"] = np.arange(len(df_local)).astype(str)
    if "post_link" not in df_local.columns:
        df_local["post_link"] = ""
    if "canonical_account_id" not in df_local.columns:
        df_local["canonical_account_id"] = ""
    if "post_date" not in df_local.columns:
        df_local["post_date"] = ""
    if "post_time" not in df_local.columns:
        df_local["post_time"] = ""
    if "content_type" not in df_local.columns:
        df_local["content_type"] = "text"
    if "is_repost" not in df_local.columns:
        df_local["is_repost"] = 0
    if "original_post_id" not in df_local.columns:
        df_local["original_post_id"] = ""
    if "original_uid" not in df_local.columns:
        df_local["original_uid"] = ""

    df_local["isi_postingan"] = df_local["isi_postingan"].astype(str).fillna("")
    for col in ["jumlah_like", "jumlah_komentar", "jumlah_share", "follower"]:
        df_local[col] = pd.to_numeric(df_local[col], errors="coerce").fillna(0).astype(int)
    df_local["user_id"] = df_local["user_id"].astype(str)
    df_local["nama"] = df_local["nama"].astype(str)
    df_local["post_id"] = df_local["post_id"].astype(str)
    df_local["canonical_account_id"] = df_local["canonical_account_id"].fillna("").astype(str)
    df_local["post_date"] = df_local["post_date"].fillna("").astype(str)
    df_local["post_time"] = df_local["post_time"].fillna("").astype(str)
    df_local["content_type"] = df_local["content_type"].fillna("text").astype(str)
    df_local["original_post_id"] = df_local["original_post_id"].fillna("").astype(str)
    df_local["original_uid"] = df_local["original_uid"].fillna("").astype(str)
    df_local["is_repost"] = df_local["is_repost"].astype(str).str.lower().isin(["1", "true", "ya", "yes", "repost"]).astype(int)

    return df_local



def normalize_obfuscated_text(text: str) -> str:
    text = str(text).lower()
    for src, dst in CHAR_SUBSTITUTIONS:
        text = text.replace(src, dst)
    for src, dst in NORMALIZATION_MAP.items():
        text = text.replace(src, dst)
    return text


def preprocess_text(text: str) -> str:
    text = normalize_obfuscated_text(str(text).lower())
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[_/\\|]", " ", text)
    text = re.sub(r"[^0-9a-zA-Z\s#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_TERM_PREPROCESS_CACHE: Dict[str, str] = {}


def _cached_preprocess_term(term: str) -> str:
    term = str(term)
    cached = _TERM_PREPROCESS_CACHE.get(term)
    if cached is not None:
        return cached
    cleaned = preprocess_text(term)
    _TERM_PREPROCESS_CACHE[term] = cleaned
    return cleaned


def term_in_text(text: str, term: str) -> bool:
    term = _cached_preprocess_term(term)
    if not term:
        return False
    # Frasa multi-kata dicari sebagai substring aman; token satu kata dicari dengan batas spasi.
    # Ini jauh lebih cepat daripada membangun regex untuk setiap term dan setiap baris dataset.
    if " " in term:
        return term in text
    padded = f" {text.replace('#', ' #')} "
    return f" {term} " in padded or f" #{term} " in padded


def find_matches(text: str, terms: List[str]) -> List[str]:
    padded = f" {text.replace('#', ' #')} "
    hits = set()
    for term in terms:
        cleaned = _cached_preprocess_term(term)
        if not cleaned:
            continue
        if " " in cleaned:
            if cleaned in text:
                hits.add(cleaned)
        elif f" {cleaned} " in padded or f" #{cleaned} " in padded:
            hits.add(cleaned)
    return sorted(hits)


def find_composite_matches(text: str, patterns: List[Tuple[List[str], str]]) -> List[str]:
    tokens = {tok.lstrip("#") for tok in text.split() if tok.strip()}
    compact_text = text.replace(" ", "").replace("#", "")
    hits = []
    for required_tokens, label in patterns:
        matched = True
        for token in required_tokens:
            token_clean = preprocess_text(token).replace(" ", "")
            if token_clean not in tokens and token_clean not in compact_text:
                matched = False
                break
        if matched:
            hits.append(preprocess_text(label))
    return sorted(set(hits))


def extract_rule_signals(original_text: str) -> Dict[str, object]:
    text = preprocess_text(original_text)
    group_matches = {group: find_matches(text, terms) for group, terms in LEXICON_GROUPS.items()}
    for group, patterns in COMPOSITE_PATTERNS.items():
        composite_hits = find_composite_matches(text, patterns)
        if composite_hits:
            group_matches[group] = sorted(set(group_matches.get(group, []) + composite_hits))
    lexicon_hits = sorted({item for values in group_matches.values() for item in values})
    anti_hits = find_matches(text, ANTI_RADICAL_CONTEXT)
    reporting_hits = find_matches(text, REPORTING_CONTEXT)
    quote_hits = find_matches(text, QUOTE_OR_REFERENCE_CONTEXT)
    negation_hits = find_matches(text, NEGATION_CONTEXT)
    call_hits = find_matches(text, CALL_TO_ACTION_TERMS)
    praise_hits = find_matches(text, GLORIFICATION_TERMS)
    strong_hits = find_matches(text, list(STRONG_INDICATORS))
    weak_hits = find_matches(text, list(WEAK_INDICATORS))
    negative_hits = find_matches(text, RULE_NEGATIVE_TERMS)
    positive_hits = find_matches(text, RULE_POSITIVE_TERMS)

    dominant_rule_category = "Tidak ada"
    if lexicon_hits:
        dominant_rule_category = max(group_matches, key=lambda k: len(group_matches[k]))

    return {
        "clean_text": text,
        "group_matches": group_matches,
        "lexicon_hits": lexicon_hits,
        "lexicon_hit_count": len(lexicon_hits),
        "category_hit_count": int(sum(bool(v) for v in group_matches.values())),
        "anti_hits": anti_hits,
        "anti_hit_count": len(anti_hits),
        "reporting_hits": reporting_hits,
        "reporting_hit_count": len(reporting_hits),
        "quote_hits": quote_hits,
        "quote_hit_count": len(quote_hits),
        "negation_hits": negation_hits,
        "negation_hit_count": len(negation_hits),
        "call_hits": call_hits,
        "call_hit_count": len(call_hits),
        "praise_hits": praise_hits,
        "praise_hit_count": len(praise_hits),
        "strong_hits": strong_hits,
        "strong_hit_count": len(strong_hits),
        "weak_hits": weak_hits,
        "weak_hit_count": len(weak_hits),
        "negative_hits": negative_hits,
        "positive_hits": positive_hits,
        "dominant_rule_category": dominant_rule_category,
        "narrative_groups_triggered": [g for g, vals in group_matches.items() if vals],
    }


def compute_rule_score(signals: Dict[str, object]) -> Tuple[float, str]:
    lexicon_hit_count = int(signals["lexicon_hit_count"])
    call_hit_count = int(signals["call_hit_count"])
    praise_hit_count = int(signals["praise_hit_count"])
    strong_hit_count = int(signals["strong_hit_count"])
    weak_hit_count = int(signals["weak_hit_count"])
    anti_hit_count = int(signals["anti_hit_count"])
    reporting_hit_count = int(signals["reporting_hit_count"])
    quote_hit_count = int(signals["quote_hit_count"])
    negation_hit_count = int(signals["negation_hit_count"])
    group_matches = signals["group_matches"]

    if lexicon_hit_count == 0 and call_hit_count == 0 and praise_hit_count == 0:
        return 0.0, "Tidak ada pemicu rule-based yang cukup kuat."

    raw_score = 0.0
    for group, matches in group_matches.items():
        if matches:
            raw_score += len(matches) * GROUP_WEIGHTS.get(group, 1.0)

    triggered_groups = [g for g, vals in group_matches.items() if vals]
    bnpt_groups = {
        "delegitimasi_sistem", "anti_nasionalisme_nkri", "doktrinasi_khilafah",
        "anti_moderasi_ulama", "intoleransi_identitas", "victimhood_emosi",
        "importasi_konflik", "demolisi_pembangkangan", "pola_propaganda",
    }
    bnpt_group_count = len([g for g in triggered_groups if g in bnpt_groups])

    raw_score += strong_hit_count * 2.6
    raw_score += weak_hit_count * 0.50
    raw_score += call_hit_count * 2.4
    raw_score += praise_hit_count * 1.9

    # Kombinasi pola BNPT: konten propaganda biasanya tidak berdiri pada satu kata,
    # melainkan menggabungkan delegitimasi + doktrinasi + emosi/identitas.
    if bnpt_group_count >= 2:
        raw_score += 1.8
    if bnpt_group_count >= 3:
        raw_score += 2.2
    if strong_hit_count > 0 and bnpt_group_count >= 1:
        raw_score += 1.6
    if len(group_matches.get("delegitimasi_sistem", [])) > 0 and len(group_matches.get("doktrinasi_khilafah", [])) > 0:
        raw_score += 2.4
    if len(group_matches.get("anti_nasionalisme_nkri", [])) > 0 and len(group_matches.get("doktrinasi_khilafah", [])) > 0:
        raw_score += 1.9
    if len(group_matches.get("anti_moderasi_ulama", [])) > 0 and len(group_matches.get("ideologis", [])) > 0:
        raw_score += 1.5
    if len(group_matches.get("intoleransi_identitas", [])) > 0 and len(group_matches.get("permusuhan_target", [])) > 0:
        raw_score += 1.4
    if len(group_matches.get("importasi_konflik", [])) > 0 and (call_hit_count > 0 or len(group_matches.get("kekerasan", [])) > 0):
        raw_score += 2.0
    if len(group_matches.get("demolisi_pembangkangan", [])) > 0:
        raw_score += 2.0

    if call_hit_count > 0 and len(group_matches.get("kekerasan", [])) > 0:
        raw_score += 2.8
    if praise_hit_count > 0 and len(group_matches.get("organisasi", [])) > 0:
        raw_score += 1.8
    if len(group_matches.get("rekrutmen", [])) > 0 and len(group_matches.get("ideologis", [])) > 0:
        raw_score += 1.6
    if len(group_matches.get("permusuhan_target", [])) > 0 and len(group_matches.get("kekerasan", [])) > 0:
        raw_score += 1.7

    raw_score -= anti_hit_count * CONTEXT_PENALTIES["anti_radical"]
    raw_score -= reporting_hit_count * CONTEXT_PENALTIES["reporting"]
    raw_score -= quote_hit_count * CONTEXT_PENALTIES["quote"]
    raw_score -= negation_hit_count * CONTEXT_PENALTIES["negation"]

    raw_score = max(raw_score, 0.0)
    score = min((raw_score / 11.8) * 100.0, 100.0)

    # False positive guard tetap dipertahankan, tetapi tidak mematikan pola BNPT kuat.
    if anti_hit_count > 0 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count == 0:
        score = min(score, 34.0)
    if reporting_hit_count > 0 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count <= 1:
        score = min(score, 42.0)
    if (quote_hit_count > 0 or negation_hit_count > 0) and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count <= 1:
        score = min(score, 48.0)
    if lexicon_hit_count <= 2 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count == 0:
        score = min(score, 40.0)

    explanation = []
    if lexicon_hit_count > 0:
        explanation.append(f"lexicon {lexicon_hit_count} istilah")
    if bnpt_group_count > 0:
        explanation.append(f"pola BNPT {bnpt_group_count} kategori")
    if strong_hit_count > 0:
        explanation.append(f"indikator kuat {strong_hit_count}")
    if call_hit_count > 0:
        explanation.append("pola ajakan")
    if praise_hit_count > 0:
        explanation.append("glorifikasi")
    if anti_hit_count > 0:
        explanation.append("konteks kontra menekan skor")
    if reporting_hit_count > 0:
        explanation.append("konteks berita menekan skor")
    if quote_hit_count > 0:
        explanation.append("indikasi kutipan")
    if negation_hit_count > 0:
        explanation.append("indikasi penolakan")

    return clamp(score), "; ".join(explanation)


def detect_sentiment_rule(text: str) -> str:
    text = preprocess_text(text)
    if any(term_in_text(text, term) for term in RULE_NEGATIVE_TERMS):
        return "NEGATIVE"
    if any(term_in_text(text, term) for term in RULE_POSITIVE_TERMS):
        return "POSITIVE"
    return "NEUTRAL"


def plot_wordcloud_from_series(series: pd.Series, title: str | None = None):
    txt = " ".join(series.dropna().astype(str).tolist())
    if not txt.strip():
        st.info("Tidak ada teks untuk WordCloud.")
        return

    wc = WordCloud(
        width=1000,
        height=400,
        background_color="white",
        stopwords=STOPWORDS_WORDCLOUD,
        collocations=False,
    ).generate(txt)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if title:
        ax.set_title(title)
    st.pyplot(fig)


def short_uid(value: str, keep: int = 6) -> str:
    value = str(value)
    return value if len(value) <= keep else value[-keep:]


def prepare_entity_columns(df_source: pd.DataFrame, use_canonical: bool = False) -> pd.DataFrame:
    df_source = df_source.copy()
    canonical = df_source.get("canonical_account_id", pd.Series([""] * len(df_source), index=df_source.index)).fillna("").astype(str).str.strip()
    if use_canonical:
        entity_id = canonical.where(canonical != "", df_source["user_id"].astype(str))
    else:
        entity_id = df_source["user_id"].astype(str)
    df_source["entity_id"] = entity_id.astype(str)
    entity_name_map = df_source.groupby("entity_id")["nama"].agg(lambda x: Counter(x.astype(str)).most_common(1)[0][0]).to_dict()
    entity_uid_count = df_source.groupby("entity_id")["user_id"].nunique().to_dict()
    entity_post_count = df_source.groupby("entity_id")["post_id"].count().to_dict()
    df_source["entity_name"] = df_source["entity_id"].map(entity_name_map)
    df_source["entity_uid_count"] = df_source["entity_id"].map(entity_uid_count).fillna(1).astype(int)
    df_source["entity_post_count"] = df_source["entity_id"].map(entity_post_count).fillna(1).astype(int)
    if use_canonical:
        df_source["entity_label"] = df_source.apply(
            lambda row: f"{row['entity_name']} [ENT:{short_uid(row['entity_id'])} • {int(row['entity_uid_count'])} UID]" if int(row["entity_uid_count"]) > 1 else f"{row['entity_name']} [ENT:{short_uid(row['entity_id'])}]",
            axis=1,
        )
    else:
        df_source["entity_label"] = df_source.apply(lambda row: f"{row['nama']} [{short_uid(row['user_id'])}]", axis=1)
    return df_source


def build_alias_review_table(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame()
    alias_df = (
        df_source.groupby("nama", as_index=False)
        .agg(
            jumlah_uid=("user_id", "nunique"),
            daftar_uid=("user_id", lambda x: ", ".join(sorted(set(map(str, x)))[:8])),
            jumlah_entitas=("entity_id", "nunique"),
            total_post=("post_id", "count"),
        )
        .sort_values(["jumlah_uid", "total_post"], ascending=False)
    )
    return alias_df[alias_df["jumlah_uid"] > 1].reset_index(drop=True)


def build_operational_queue(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame()
    cols = [
        "nama", "user_id", "final_risk_score", "priority_score", "risk_level", "priority_level",
        "semantic_label", "anomali_flag", "total_engagement", "alasan_deteksi", "saran_tindak_lanjut"
    ]
    queue = df_source[cols].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
    queue.insert(0, "urutan", np.arange(1, len(queue) + 1))
    return queue


def build_data_quality_summary(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame(columns=["indikator", "nilai"])
    duplicate_post_id = int(df_source["post_id"].duplicated().sum())
    exact_duplicate_text = int(df_source["clean_text"].duplicated().sum()) if "clean_text" in df_source.columns else 0
    multi_post_accounts = int((df_source.groupby("entity_id")["post_id"].count() >= 2).sum()) if "entity_id" in df_source.columns else int((df_source.groupby("user_id")["post_id"].count() >= 2).sum())
    alias_candidates = int((df_source.groupby("nama")["user_id"].nunique() > 1).sum())
    missing_dates = int((df_source.get("post_date", pd.Series([""] * len(df_source))).astype(str).str.strip() == "").sum())
    repost_rows = int(df_source.get("is_repost", pd.Series([0] * len(df_source))).astype(int).sum())
    quality_rows = [
        ("Akun multi-post", multi_post_accounts),
        ("Display name dengan >1 UID", alias_candidates),
        ("Duplicate Post_ID", duplicate_post_id),
        ("Duplicate clean_text", exact_duplicate_text),
        ("Baris repost", repost_rows),
        ("Post tanpa tanggal", missing_dates),
    ]
    return pd.DataFrame(quality_rows, columns=["indikator", "nilai"])


def build_ego_graph(G: nx.Graph, center_node: str, radius: int = 1) -> nx.Graph:
    if G is None or G.number_of_nodes() == 0 or center_node not in G:
        return nx.Graph()
    return nx.ego_graph(G, center_node, radius=radius)


def build_account_narrative_heatmap(df_source: pd.DataFrame, account_id_col: str = "entity_id", account_name_col: str = "entity_name"):
    if df_source.empty:
        return None
    high = df_source[df_source["final_risk_score"] >= df_source["final_risk_score"].median()].copy()
    if high.empty:
        high = df_source.copy()
    pivot = pd.pivot_table(
        high,
        index=account_name_col,
        columns="semantic_label",
        values="post_id",
        aggfunc="count",
        fill_value=0,
    )
    if pivot.empty:
        return None
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).head(12).index]
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Reds",
        labels=dict(x="Narasi", y="Akun", color="Jumlah Post"),
    )
    apply_plotly_theme(fig, "Heatmap Akun vs Narasi")
    fig.update_layout(coloraxis_colorbar_title="Jumlah")
    return fig


def build_biltus_bullets(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, risk_threshold: float, priority_threshold: float) -> List[str]:
    bullets = []
    bullets.append(f"Dataset memuat {len(df_all):,} posting dari {df_all['entity_id'].nunique():,} entitas analitik.")
    bullets.append(f"Sebanyak {int((df_all['final_risk_score'] >= risk_threshold).sum()):,} posting berada di atas threshold high risk {risk_threshold:.0f}%.")
    bullets.append(f"Sebanyak {int((df_all['priority_score'] >= priority_threshold).sum()):,} posting masuk antrean prioritas investigasi.")
    top_narr = df_all['semantic_label'].value_counts().head(3)
    if not top_narr.empty:
        bullets.append("Narasi dominan saat ini: " + ", ".join([f"{idx} ({val})" for idx, val in top_narr.items()]) + ".")
    if not account_summary.empty:
        top = account_summary.iloc[0]
        bullets.append(f"Entitas paling menonjol: {top['nama']} ({top['user_id']}) dengan avg risk {top['avg_risk']:.1f}% dan {int(top['high_risk_posts'])} posting high risk.")
    if not edge_rows.empty:
        edge = edge_rows.iloc[0]
        bullets.append(f"Relasi narasi terkuat: {edge['akun_1']} ↔ {edge['akun_2']} (similarity {edge['similarity']:.2f}, pair_count {int(edge['pair_count'])}).")
    borderline = int(((df_all['anti_hit_count'] > 0) | (df_all['reporting_hit_count'] > 0) | (df_all['quote_hit_count'] > 0) | (df_all['negation_hit_count'] > 0)).sum())
    bullets.append(f"False positive control aktif pada {borderline:,} posting melalui konteks kontra, pemberitaan, kutipan, atau negasi.")
    return bullets




def parse_post_datetime_columns(df_source: pd.DataFrame) -> pd.DataFrame:
    df_source = df_source.copy()
    date_raw = df_source.get("post_date", pd.Series([""] * len(df_source), index=df_source.index)).fillna("").astype(str).str.strip()
    time_raw = df_source.get("post_time", pd.Series([""] * len(df_source), index=df_source.index)).fillna("").astype(str).str.strip()
    combined = (date_raw + " " + time_raw).str.strip()
    dt = pd.to_datetime(combined, errors="coerce", dayfirst=True)
    if dt.isna().all():
        dt = pd.to_datetime(date_raw, errors="coerce", dayfirst=True)
    df_source["post_datetime"] = dt
    df_source["has_valid_datetime"] = df_source["post_datetime"].notna()
    return df_source


def format_period_label(df_source: pd.DataFrame) -> str:
    if df_source is None or df_source.empty or "post_datetime" not in df_source.columns:
        return "Periode tidak tersedia"
    valid = df_source["post_datetime"].dropna()
    if valid.empty:
        return "Periode tidak tersedia"
    return f"{valid.min().strftime('%d %b %Y')} s.d. {valid.max().strftime('%d %b %Y')}"


def build_5w1h_summary(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> Dict[str, str]:
    top_narratives = df_all["semantic_label"].value_counts().head(3)
    what = ", ".join([f"{idx} ({val} posting)" for idx, val in top_narratives.items()]) if not top_narratives.empty else "Belum ada narasi dominan yang menonjol"
    top_accounts = account_summary.head(3)
    who = "; ".join([f"{row['nama']} ({row['user_id']})" for _, row in top_accounts.iterrows()]) if not top_accounts.empty else "Belum ada akun dominan"
    when = period_label
    where = "Facebook / dataset unggahan operator"
    why = "Narasi diprioritaskan karena memperlihatkan delegitimasi, doktrinasi, rekrutmen, ajakan, atau amplifikasi isu yang berpotensi mengganggu stabilitas opini digital."
    if not edge_rows.empty:
        top_edge = edge_rows.iloc[0]
        how = f"Penyebaran terlihat melalui akun dominan, multi-post, dan relasi narasi serupa seperti {top_edge['akun_1']} ↔ {top_edge['akun_2']} (similarity {top_edge['similarity']:.2f})."
    else:
        how = "Penyebaran terutama terbaca dari pengulangan narasi pada akun multi-post dan konten berisiko tinggi, walau relasi graf belum kuat pada threshold aktif."
    return {"What": what, "Who": who, "When": when, "Where": where, "Why": why, "How": how}


def build_intelligence_assessment(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> Dict[str, object]:
    summary = build_5w1h_summary(df_all, account_summary, edge_rows, period_label)
    top_narrative = df_all["semantic_label"].value_counts().idxmax() if not df_all.empty else "Belum terdefinisi"
    critical_count = int((df_all["risk_level"] == "Kritis").sum()) if "risk_level" in df_all.columns else 0
    high_priority = int((df_all["priority_level"].isin(["Prioritas Kritis", "Prioritas Tinggi"])).sum()) if "priority_level" in df_all.columns else 0
    anomaly_priority = int(((df_all["anomali_flag"] == "Anomali") & (df_all["priority_score"] >= 75)).sum()) if "anomali_flag" in df_all.columns and "priority_score" in df_all.columns else 0
    multi_narr = int((account_summary["narrative_diversity"] >= 2).sum()) if not account_summary.empty and "narrative_diversity" in account_summary.columns else 0
    warning_level = "Tinggi" if critical_count > 0 or high_priority >= 10 else "Sedang" if high_priority >= 3 else "Rendah"
    warning = f"Peringatan {warning_level}: narasi {top_narrative.lower()} menjadi isu utama pada periode {period_label}."
    analysis_lines = [
        f"Isu dominan yang muncul adalah {summary['What']}. Fokus utama bukan sekadar jumlah post, tetapi kombinasi antara skor hybrid, pengulangan narasi antar akun, dan konteks penguat seperti ajakan, glorifikasi, atau delegitimasi.",
        f"Akun yang paling menonjol saat ini adalah {summary['Who']}. Pola ini menunjukkan bahwa sebagian paparan narasi tidak tersebar merata, melainkan bertumpu pada akun tertentu yang berperan sebagai pembawa isu atau penguat resonansi.",
        f"Selama {period_label}, sistem mencatat {critical_count} posting berisiko kritis, {high_priority} posting berprioritas tinggi/kritis, dan {anomaly_priority} posting prioritas dengan engagement anomali. Angka ini dipakai sebagai indikator dukung, bukan sebagai isi utama briefing.",
        f"Terdapat {multi_narr} entitas yang membawa lebih dari satu narasi. Secara intelijen, hal ini penting karena menunjukkan pergeseran atau kombinasi tema, misalnya dari delegitimasi ke doktrinasi, lalu ke rekrutmen atau ajakan.",
        "False positive control tetap aktif melalui konteks kontra-radikalisme, pemberitaan, kutipan, dan negasi. Konteks tersebut menurunkan skor, tetapi tidak otomatis menghapus risiko bila terdapat indikator kuat atau kemiripan semantik yang tinggi.",
    ]
    follow_up = [
        "Lakukan review manual terarah pada akun prioritas dan pasangan relasi terkuat sebelum disusun menjadi produk final.",
        "Gunakan periodisasi untuk membedakan apakah isu sedang stabil, naik, atau muncul karena momentum tertentu.",
        "Bila narasi dominan mengarah pada delegitimasi, rekrutmen, atau ajakan, prioritaskan monitoring lanjutan dan penyusunan kontra-narasi yang spesifik.",
    ]
    return {"warning": warning, "fivew1h": summary, "analysis_lines": analysis_lines, "follow_up": follow_up}



def _brief_add_card(fig, x, y, w, h, title, body_lines=None, face="#ffffff", edge="#dbe4f0", title_color="#0f172a", body_color="#334155", title_size=14, body_size=10.5, alpha=1.0, max_title_lines=2):
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.022",
        linewidth=1.0,
        edgecolor=edge,
        facecolor=face,
        alpha=alpha,
        transform=fig.transFigure,
        zorder=2,
    )
    fig.add_artist(card)

    title_wrap = max(16, int(w * 42))
    title_lines = wrap(str(title), width=title_wrap)[:max_title_lines]
    if len(wrap(str(title), width=title_wrap)) > max_title_lines:
        title_lines[-1] = shorten(title_lines[-1], width=max(12, title_wrap - 2), placeholder="…")

    title_y = y + h - 0.030
    for idx, line in enumerate(title_lines):
        fig.text(x + 0.018, title_y - idx * 0.022, line, fontsize=title_size, fontweight="bold", color=title_color, ha="left", va="top", zorder=3)

    yy = title_y - (0.028 * len(title_lines)) - 0.012
    available_bottom = y + 0.018
    body_wrap = max(20, int(w * 48))
    for line in body_lines or []:
        wrapped = wrap(str(line), width=body_wrap) or [""]
        for sub in wrapped:
            if yy < available_bottom + 0.004:
                fig.text(x + 0.018, available_bottom, "…", fontsize=body_size, color=body_color, ha="left", va="bottom", zorder=3)
                return
            fig.text(x + 0.018, yy, sub, fontsize=body_size, color=body_color, ha="left", va="top", zorder=3)
            yy -= 0.019
        yy -= 0.004


def _brief_draw_top_band(fig, title, subtitle="", bg="#0f172a", accent="#991b1b", light="#e2e8f0"):
    fig.patches.extend([
        Rectangle((0, 0.90), 1, 0.10, transform=fig.transFigure, facecolor=bg, zorder=0),
        Rectangle((0, 0.88), 1, 0.018, transform=fig.transFigure, facecolor=accent, zorder=0),
    ])
    title_lines = wrap(str(title), width=34)[:2]
    fig.text(0.06, 0.955, title_lines[0], fontsize=21, fontweight="bold", color="white", ha="left", va="top")
    if len(title_lines) > 1:
        fig.text(0.06, 0.928, title_lines[1], fontsize=21, fontweight="bold", color="white", ha="left", va="top")
    if subtitle:
        sub_lines = wrap(str(subtitle), width=90)[:2]
        for i, line in enumerate(sub_lines):
            fig.text(0.06, 0.905 - i*0.017, line, fontsize=9.8, color=light, ha="left", va="top")


def _pdf_make_brief_cover_page(dataset_name: str, period_label: str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("#08111f")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.patches.extend([
        Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor="#08111f", zorder=0),
        Rectangle((0.055, 0.065), 0.89, 0.87, transform=fig.transFigure, facecolor="#0c1630", alpha=0.98, zorder=1),
        Rectangle((0.055, 0.845), 0.89, 0.018, transform=fig.transFigure, facecolor="#991b1b", zorder=2),
        Rectangle((0.055, 0.823), 0.89, 0.012, transform=fig.transFigure, facecolor="#2563eb", zorder=2),
    ])

    title_lines = wrap("ANALISIS NARASI RADIKAL DIGITAL", width=22)
    fig.text(0.095, 0.745, title_lines[0], fontsize=24, fontweight="bold", color="white", ha="left")
    if len(title_lines) > 1:
        fig.text(0.095, 0.705, title_lines[1], fontsize=24, fontweight="bold", color="white", ha="left")
    fig.text(0.095, 0.635, "Hasil Analisis Narasi Radikal Digital Berbasis Sistem Analitik", fontsize=13.5, color="#cbd5e1", ha="left")
    fig.text(0.095, 0.565, "INTEL BRIEF", fontsize=34, fontweight="bold", color="#f8fafc", ha="left")
    fig.text(0.095, 0.515, "Produk ringkas untuk paparan pimpinan", fontsize=12, color="#94a3b8", ha="left")

    _brief_add_card(fig, 0.09, 0.26, 0.38, 0.17, "Profil Analisis", [
        f"Dataset: {dataset_name}",
        f"Periode: {period_label}",
        "Sumber: unggahan operator / dashboard",
    ], face="#101d39", edge="#1e293b", title_color="#f8fafc", body_color="#dbeafe", title_size=14, body_size=10.5)

    _brief_add_card(fig, 0.51, 0.26, 0.34, 0.17, "Karakter Produk", [
        "Berbasis 5W+1H, warning utama, akun prioritas, jejaring, dan tindak lanjut.",
        "Angka dipilih seperlunya agar mudah dipaparkan kepada pimpinan.",
    ], face="#101d39", edge="#1e293b", title_color="#f8fafc", body_color="#dbeafe", title_size=14, body_size=10.3)

    fig.text(0.095, 0.145, "Badan Intelijen Negara", fontsize=12.2, color="#f8fafc", ha="left")
    fig.text(0.095, 0.089, datetime.now().strftime("Jakarta, %d %B %Y"), fontsize=10.2, color="#94a3b8", ha="left")
    return fig


def _pdf_make_brief_sistematika_page():
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Sistematika", "Alur singkat produk paparan")
    items = [
        ("1", "Ringkasan Intelijen", "Warning utama, isu dominan, dan titik perhatian pimpinan."),
        ("2", "5W + 1H", "What, Who, When, Where, Why, dan How secara singkat."),
        ("3", "Perkembangan Narasi Prioritas", "Isu inti, akun dominan, tren, dan implikasi analitis."),
        ("4", "Akun dan Jejaring Prioritas", "Entitas yang perlu dipantau dan relasi terkuat."),
        ("5", "Implikasi dan Tindak Lanjut", "Arah tindakan, review manual, dan fokus monitoring."),
        ("6", "Lampiran Singkat", "Watchlist akun dan konten prioritas sebagai dukung paparan."),
    ]
    y = 0.77
    for num, title, desc in items:
        circ = FancyBboxPatch((0.09, y - 0.015), 0.07, 0.055, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#991b1b", edgecolor="#7f1d1d", transform=fig.transFigure)
        fig.add_artist(circ)
        fig.text(0.125, y + 0.013, num, fontsize=18, fontweight="bold", color="white", ha="center", va="center")
        _brief_add_card(fig, 0.19, y - 0.01, 0.70, 0.085, title, [desc], face="#f8fafc", edge="#dbe4f0", title_size=14, body_size=10.5)
        y -= 0.11
    return fig


def _pdf_make_warning_summary_page(intel: Dict[str, object], df_all: pd.DataFrame, account_summary: pd.DataFrame, period_label: str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Ringkasan Intelijen", intel.get("warning", ""))
    total_posts = len(df_all)
    total_entities = int(df_all["entity_id"].nunique()) if "entity_id" in df_all.columns else int(df_all["user_id"].nunique())
    high_risk = int((df_all["final_risk_score"] >= 65).sum()) if "final_risk_score" in df_all.columns else 0
    priority_count = int((df_all["priority_score"] >= 75).sum()) if "priority_score" in df_all.columns else 0
    cards = [
        (0.07, 0.73, 0.19, 0.10, "Total Post", [f"{total_posts:,}", "baris dianalisis"]),
        (0.29, 0.73, 0.19, 0.10, "Entitas", [f"{total_entities:,}", "akun / entitas"]),
        (0.51, 0.73, 0.19, 0.10, "High Risk", [f"{high_risk:,}", "post berisiko tinggi"]),
        (0.73, 0.73, 0.19, 0.10, "Prioritas", [f"{priority_count:,}", "konten investigasi"]),
    ]
    for x, y, w, h, title, lines in cards:
        _brief_add_card(fig, x, y, w, h, title, lines, face="#0f172a", edge="#1e293b", title_color="#f8fafc", body_color="#dbeafe", title_size=12.5, body_size=11.5)

    analysis_lines = intel.get("analysis_lines", [])[:3]
    _brief_add_card(fig, 0.07, 0.48, 0.86, 0.18, "Temuan Utama", analysis_lines, face="#fff7ed", edge="#fed7aa", title_color="#9a3412", body_color="#7c2d12", title_size=14.5, body_size=10.2)

    top_narr = df_all["semantic_label"].value_counts().head(3)
    nar_text = [f"{idx}: {val} posting" for idx, val in top_narr.items()] if not top_narr.empty else ["Belum ada narasi dominan."]
    top_acc_text = ["Belum ada akun prioritas."]
    if account_summary is not None and not account_summary.empty:
        top_acc_text = [
            f"{row['nama']} ({row['user_id']}) | avg risk {row['avg_risk']:.1f}%"
            for _, row in account_summary.head(4).iterrows()
        ]
    _brief_add_card(fig, 0.07, 0.24, 0.40, 0.17, "Narasi Dominan", nar_text, face="#f8fafc", edge="#dbe4f0", body_size=10.2)
    _brief_add_card(fig, 0.53, 0.24, 0.40, 0.17, "Akun Menonjol", top_acc_text, face="#f8fafc", edge="#dbe4f0", body_size=10.0)

    fig.text(0.07, 0.15, f"Periode pemantauan: {period_label}", fontsize=10.6, color="#475569", ha="left")
    fig.text(0.07, 0.12, "Penekanan utama brief ini adalah arah narasi, aktor pembawa isu, dan indikasi eskalasi, bukan banyaknya angka teknis.", fontsize=10.1, color="#64748b", ha="left")
    return fig


def _pdf_make_5w1h_cards_page(fivew1h: Dict[str, str]):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "5W + 1H", "Ringkasan cepat untuk kebutuhan paparan pimpinan")
    entries = [
        ("What", fivew1h.get("What", "-")),
        ("Who", fivew1h.get("Who", "-")),
        ("When", fivew1h.get("When", "-")),
        ("Where", fivew1h.get("Where", "-")),
        ("Why", fivew1h.get("Why", "-")),
        ("How", fivew1h.get("How", "-")),
    ]
    positions = [(0.07,0.66),(0.52,0.66),(0.07,0.44),(0.52,0.44),(0.07,0.22),(0.52,0.22)]
    for (title, body), (x, y) in zip(entries, positions):
        _brief_add_card(fig, x, y, 0.39, 0.16, title, [body], face="#f8fafc", edge="#cbd5e1", title_color="#0f172a", body_color="#334155", title_size=15, body_size=10.5)
    return fig


def _pdf_make_momentum_summary_page(momentum_insight: Dict[str, object], period_label: str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Eksploitasi Momentum", f"Pembacaan periodisasi dan momentum untuk periode {period_label}")
    lines = build_momentum_intel_brief_lines(pd.DataFrame(), momentum_insight)
    _brief_add_card(fig, 0.07, 0.70, 0.86, 0.18, "Ringkasan Momentum", lines, face="#ecfeff", edge="#a5f3fc", title_color="#155e75", body_color="#155e75", title_size=14.5, body_size=10.1)
    mc = momentum_insight.get("momentum_counts", pd.DataFrame())
    dom_narr = momentum_insight.get("dominant_narratives", [])
    dom_acc = momentum_insight.get("dominant_accounts", [])
    top_mom = [f"{row['momentum']} | {int(row['jumlah_post'])} post | avg risk {float(row['avg_risk']):.1f}%" for _, row in mc.head(4).iterrows()] if mc is not None and not mc.empty else ["Belum ada momentum dominan."]
    _brief_add_card(fig, 0.07, 0.46, 0.40, 0.16, "Momentum Dominan", top_mom, face="#f8fafc", edge="#dbe4f0", body_size=9.7)
    _brief_add_card(fig, 0.53, 0.46, 0.40, 0.16, "Narasi pada Momentum Aktif", dom_narr or ["Belum ada narasi dominan pada momentum aktif."], face="#f8fafc", edge="#dbe4f0", body_size=9.7)
    _brief_add_card(fig, 0.07, 0.24, 0.86, 0.14, "Aktor Menonjol pada Momentum Aktif", dom_acc or ["Belum ada aktor dominan pada momentum aktif."], face="#fff7ed", edge="#fed7aa", title_color="#9a3412", body_color="#7c2d12", body_size=9.7)
    _brief_add_card(fig, 0.07, 0.08, 0.86, 0.10, "Makna Intelijen", ["Momentum dipakai untuk membedakan apakah narasi muncul karena peristiwa simbolik, hari besar, atau sengaja ditumpangkan ke isu aktual. Pembacaan ini penting agar operator tidak berhenti pada volume narasi semata."], face="#f8fafc", edge="#dbe4f0", body_size=9.6)
    return fig


def _pdf_make_issue_story_page(section: Dict[str, object], period_label: str, index: int):
    issue_name = section["issue_name"]
    issue_df = section["issue_df"]
    issue_accounts = section["issue_accounts"]
    issue_edges = section["issue_edges"]
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, f"Narasi Prioritas {index}", issue_name)

    total_posts = len(issue_df)
    entity_count = int(issue_df["entity_id"].nunique()) if "entity_id" in issue_df.columns else int(issue_df["user_id"].nunique())
    _brief_add_card(fig, 0.07, 0.76, 0.40, 0.10, "Ikhtisar Isu", [
        f"Periode: {period_label}",
        f"Posting: {total_posts:,} | Entitas: {entity_count:,}",
    ], face="#0f172a", edge="#1e293b", title_color="#f8fafc", body_color="#dbeafe", title_size=12.8, body_size=10.8)
    _brief_add_card(fig, 0.53, 0.76, 0.40, 0.10, "Dasar Identifikasi", [shorten(section.get("query", "-"), width=118, placeholder="…")], face="#f8fafc", edge="#dbe4f0", title_size=12.8, body_size=9.6)

    chart1 = fig.add_axes([0.08, 0.48, 0.38, 0.20])
    if "post_datetime" in issue_df.columns and issue_df["post_datetime"].notna().any():
        trend_src = issue_df.dropna(subset=["post_datetime"]).copy()
        trend_src["_date"] = trend_src["post_datetime"].dt.date
        trend = trend_src.groupby("_date")["post_id"].count().reset_index(name="jumlah")
        chart1.plot(trend["_date"].astype(str), trend["jumlah"], marker="o", color="#2563eb", linewidth=2)
        chart1.tick_params(axis="x", rotation=35, labelsize=8)
        chart1.grid(axis="y", alpha=0.25)
    else:
        chart1.text(0.5, 0.5, "Data waktu tidak tersedia", ha="center", va="center", color="#64748b")
        chart1.set_xticks([]); chart1.set_yticks([])
    chart1.set_title("Tren Exposure", fontsize=11, fontweight="bold")

    chart2 = fig.add_axes([0.54, 0.48, 0.36, 0.20])
    risk_dist = issue_df["risk_level"].value_counts().reindex(["Kritis","Tinggi","Sedang","Rendah"], fill_value=0)
    if risk_dist.sum() > 0:
        chart2.pie(risk_dist.values, labels=risk_dist.index, autopct="%1.0f%%", startangle=90, colors=["#991b1b", "#dc2626", "#f59e0b", "#22c55e"], textprops={"fontsize":8})
    else:
        chart2.text(0.5, 0.5, "Tidak ada sebaran risiko", ha="center", va="center", color="#64748b")
        chart2.set_xticks([]); chart2.set_yticks([])
    chart2.set_title("Komposisi Risiko", fontsize=11, fontweight="bold")

    top_acc_lines = ["Belum ada akun dominan."]
    if issue_accounts is not None and not issue_accounts.empty:
        top_acc_lines = [
            f"{row['nama']} | avg risk {row['avg_risk']:.1f}% | prioritas {int(row['priority_posts'])}"
            for _, row in issue_accounts.head(3).iterrows()
        ]
    rel_lines = ["Belum ada relasi kuat pada isu ini."]
    if issue_edges is not None and not issue_edges.empty:
        rel_lines = [
            f"{row['akun_1']} ↔ {row['akun_2']} | sim {float(row['similarity']):.2f} | pairs {int(row.get('pair_count',0))}"
            for _, row in issue_edges.head(2).iterrows()
        ]
    _brief_add_card(fig, 0.07, 0.24, 0.40, 0.17, "Akun Menonjol", top_acc_lines, face="#f8fafc", edge="#dbe4f0", body_size=10.0)
    _brief_add_card(fig, 0.53, 0.24, 0.40, 0.17, "Relasi Kunci", rel_lines, face="#f8fafc", edge="#dbe4f0", body_size=10.0)

    analyst_lines = section.get("bullets", [])[:3]
    analyst_lines = [shorten(str(x), width=150, placeholder="…") for x in analyst_lines]
    _brief_add_card(fig, 0.07, 0.08, 0.86, 0.10, "Catatan Analitis", analyst_lines, face="#fff7ed", edge="#fed7aa", title_color="#9a3412", body_color="#7c2d12", title_size=12.8, body_size=9.8)
    return fig


def _pdf_make_network_priority_page(account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Akun dan Jejaring Prioritas", f"Snapshot periode {period_label}")

    ax1 = fig.add_axes([0.08, 0.52, 0.38, 0.24])
    top_accounts = account_summary.head(5).sort_values("avg_risk") if account_summary is not None and not account_summary.empty else pd.DataFrame()
    if not top_accounts.empty:
        ax1.barh(top_accounts["nama"].astype(str), top_accounts["avg_risk"], color="#dc2626")
        ax1.set_xlabel("Avg Risk (%)")
    else:
        ax1.text(0.5, 0.5, "Tidak ada akun prioritas", ha="center", va="center")
        ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("Watchlist Akun", fontsize=12, fontweight="bold")
    ax1.grid(axis="x", alpha=0.2)

    ax2 = fig.add_axes([0.54, 0.52, 0.36, 0.24])
    rel = edge_rows.head(5) if edge_rows is not None and not edge_rows.empty else pd.DataFrame()
    if not rel.empty:
        labels = [f"{shorten(str(a), width=18, placeholder='…')} ↔ {shorten(str(b), width=18, placeholder='…')}" for a, b in zip(rel["akun_1"], rel["akun_2"])]
        ax2.barh(labels[::-1], rel["similarity"].astype(float).tolist()[::-1], color="#2563eb")
        ax2.set_xlabel("Similarity")
    else:
        ax2.text(0.5, 0.5, "Belum ada relasi kuat", ha="center", va="center")
        ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("Relasi Terkuat", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", alpha=0.2)

    acc_lines = ["Belum ada akun prioritas."]
    if not top_accounts.empty:
        acc_lines = [
            f"{row['nama']} ({row['user_id']}) | {row.get('dominant_narrative','-')} | avg risk {row['avg_risk']:.1f}%"
            for _, row in top_accounts.sort_values(["avg_risk","priority_posts"], ascending=False).iterrows()
        ]
    edge_lines = ["Belum ada edge relevan."]
    if not rel.empty:
        edge_lines = [
            f"{row['akun_1']} ↔ {row['akun_2']} | similarity {float(row['similarity']):.2f} | {row.get('relation','-')}"
            for _, row in rel.iterrows()
        ]
    _brief_add_card(fig, 0.07, 0.24, 0.40, 0.18, "Watchlist Entitas", acc_lines, face="#f8fafc", edge="#dbe4f0", body_size=9.9)
    _brief_add_card(fig, 0.53, 0.24, 0.40, 0.18, "Interpretasi Jejaring", edge_lines, face="#f8fafc", edge="#dbe4f0", body_size=9.9)
    _brief_add_card(fig, 0.07, 0.10, 0.86, 0.09, "Catatan", [
        "Halaman ini sengaja menampilkan jejaring secara ringkas agar mudah dibaca pimpinan. Detail edge lengkap tetap tersedia di dashboard dan full report.",
    ], face="#eef2ff", edge="#c7d2fe", title_color="#3730a3", body_color="#3730a3", title_size=12.5, body_size=9.7)
    return fig


def _pdf_make_followup_action_page(intel: Dict[str, object], strategic_recommendations: List[str]):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Implikasi dan Tindak Lanjut", "Arah tindakan operasional dan poin atensi")
    follow = intel.get("follow_up", [])[:4]
    recs = strategic_recommendations[:4] if strategic_recommendations else []
    analysis_lines = [shorten(str(x), width=140, placeholder="…") for x in intel.get("analysis_lines", [])[:3]]
    _brief_add_card(fig, 0.07, 0.66, 0.40, 0.18, "Implikasi Intelijen", analysis_lines, face="#fff7ed", edge="#fed7aa", title_color="#9a3412", body_color="#7c2d12", body_size=9.8)
    _brief_add_card(fig, 0.53, 0.66, 0.40, 0.18, "Tindak Lanjut Utama", follow, face="#ecfeff", edge="#a5f3fc", title_color="#0f766e", body_color="#155e75", body_size=9.8)
    _brief_add_card(fig, 0.07, 0.40, 0.40, 0.16, "Aksi Operasional", recs, face="#f8fafc", edge="#dbe4f0", body_size=9.7)
    _brief_add_card(fig, 0.53, 0.40, 0.40, 0.16, "Catatan Penggunaan", [
        "Brief ini dipakai sebagai bahan paparan dan arahan, bukan sebagai dasar keputusan otomatis tanpa review manual.",
        "False positive control tetap aktif melalui konteks kontra, pemberitaan, kutipan, dan negasi.",
    ], face="#f8fafc", edge="#dbe4f0", body_size=9.7)
    boxes = [
        (0.07, 0.16, "Monitoring", "Pantau kontinuitas isu dan akun yang berulang."),
        (0.29, 0.16, "Review Manual", "Validasi posting prioritas dan relasi terkuat."),
        (0.51, 0.16, "Kontra Narasi", "Susun balasan tematik sesuai narasi dominan."),
        (0.73, 0.16, "Pendalaman", "Dalami akun kunci, intensitas, dan pergeseran tema."),
    ]
    for x, y, title, body in boxes:
        _brief_add_card(fig, x, y, 0.18, 0.11, title, [body], face="#0f172a", edge="#1e293b", title_color="#f8fafc", body_color="#dbeafe", title_size=11.8, body_size=9.0)
    return fig


def _pdf_make_content_watchlist_page(top_posts: pd.DataFrame):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    _brief_draw_top_band(fig, "Lampiran Singkat", "Konten prioritas untuk mendukung paparan")
    if top_posts is None or top_posts.empty:
        _brief_add_card(fig, 0.07, 0.72, 0.86, 0.14, "Konten Prioritas", ["Belum ada konten prioritas yang dapat ditampilkan."], face="#f8fafc", edge="#dbe4f0")
        return fig

    y_positions = [0.73, 0.55, 0.37, 0.19]
    for y, (_, row) in zip(y_positions, top_posts.head(4).iterrows()):
        title = f"{row.get('nama','-')} | {row.get('semantic_label','-')} | Risk {float(row.get('final_risk_score',0)):.1f}%"
        excerpt = shorten(str(row.get("isi_postingan", "-")), width=170, placeholder="…")
        deteksi = shorten(str(row.get("alasan_deteksi", "-")), width=120, placeholder="…")
        _brief_add_card(fig, 0.07, y, 0.86, 0.13, title, [excerpt, f"Indikator Sistem: {deteksi}"], face="#f8fafc", edge="#dbe4f0", title_size=12.2, body_size=9.5)
    return fig


def build_issue_brief_sections(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, max_issues: int = 3) -> List[Dict[str, object]]:
    sections: List[Dict[str, object]] = []
    if df_all is None or df_all.empty:
        return sections

    counts = df_all["semantic_label"].fillna("Tidak terdefinisi").value_counts()
    for issue_name, _ in counts.head(max_issues).items():
        issue_df = df_all[df_all["semantic_label"].astype(str) == str(issue_name)].copy()
        if issue_df.empty:
            continue

        entity_col = "entity_id" if "entity_id" in issue_df.columns else "user_id"
        entity_ids = set(issue_df[entity_col].astype(str).tolist())

        issue_accounts = pd.DataFrame()
        if account_summary is not None and not account_summary.empty:
            issue_accounts = account_summary[account_summary["user_id"].astype(str).isin(entity_ids)].copy()
            if not issue_accounts.empty:
                issue_accounts = issue_accounts.sort_values(["avg_risk", "priority_posts", "high_risk_posts"], ascending=False)

        issue_edges = pd.DataFrame()
        if edge_rows is not None and not edge_rows.empty:
            uid1 = edge_rows["uid_1"].astype(str) if "uid_1" in edge_rows.columns else pd.Series([], dtype=str)
            uid2 = edge_rows["uid_2"].astype(str) if "uid_2" in edge_rows.columns else pd.Series([], dtype=str)
            if len(uid1) > 0 and len(uid2) > 0:
                issue_edges = edge_rows[uid1.isin(entity_ids) | uid2.isin(entity_ids)].copy()
                if not issue_edges.empty:
                    issue_edges = issue_edges.sort_values(["similarity", "pair_count"], ascending=False)

        top_entity_text = "Belum ada akun dominan."
        if issue_accounts is not None and not issue_accounts.empty:
            top_row = issue_accounts.iloc[0]
            top_entity_text = f"Akun/entitas menonjol adalah {top_row['nama']} ({top_row['user_id']}) dengan avg risk {float(top_row['avg_risk']):.1f}% dan {int(top_row['priority_posts'])} posting prioritas."

        network_text = "Relasi jejaring pada isu ini belum menonjol pada threshold aktif."
        if issue_edges is not None and not issue_edges.empty:
            top_edge = issue_edges.iloc[0]
            network_text = f"Relasi terkuat terlihat antara {top_edge['akun_1']} dan {top_edge['akun_2']} dengan similarity {float(top_edge['similarity']):.2f} dan {int(top_edge.get('pair_count', 0))} pasangan post terkait."

        trend_text = f"Pada periode {period_label}, narasi {str(issue_name).lower()} muncul sebagai salah satu tema utama yang dibawa akun prioritas dan pengulang isu."
        implication_text = (
            "Secara intelijen, isu ini tidak dibaca hanya dari jumlah posting, tetapi dari kombinasi risk score hybrid, "
            "konsistensi tema, aktor pembawa isu, dan kemungkinan eskalasi ke delegitimasi, rekrutmen, atau ajakan yang lebih tajam."
        )
        query_text = (
            "Dasar identifikasi: kombinasi lexicon rule-based, semantic similarity terhadap prototipe narasi, "
            "penekanan false positive melalui context suppression, dan priority score sistem."
        )

        sections.append({
            "issue_name": issue_name,
            "issue_df": issue_df,
            "issue_accounts": issue_accounts,
            "issue_edges": issue_edges,
            "query": query_text,
            "bullets": [trend_text, top_entity_text, network_text, implication_text],
        })
    return sections



def _brief_issue_action_map(issue_name: str) -> tuple[str, str, str]:
    mapping = {
        "Ajakan Kekerasan": (
            "dinilai memiliki urgensi tinggi karena memuat unsur ajakan atau legitimasi kekerasan yang paling dekat dengan eskalasi operasional.",
            "Bila pola ini berulang pada akun yang sama atau didukung amplifikasi engagement, isu berpotensi bergeser dari propaganda menjadi mobilisasi emosional yang lebih eksplisit.",
            "Pisahkan evidensi per akun, prioritaskan review manual kata kerja ajakan, dan cek apakah ada target atau sasaran permusuhan yang konsisten.",
        ),
        "Rekrutmen / Baiat": (
            "dinilai strategis karena narasi ini tidak hanya menyebarkan gagasan, tetapi juga membuka pintu pengikatan identitas dan ajakan bergabung.",
            "Apabila frekuensi ajakan, penyebutan baiat, atau ajakan hijrah meningkat, narasi dapat berkembang menjadi kanal perekrutan yang lebih terstruktur.",
            "Prioritaskan identifikasi akun pengarah, pola migrasi kanal, serta pengulangan ajakan bergabung atau baiat di beberapa posting.",
        ),
        "Glorifikasi Martir": (
            "dinilai berbahaya karena membungkus kekerasan dengan legitimasi moral dan simbolik, sehingga dapat memperluas penerimaan terhadap aksi ekstrem.",
            "Jika glorifikasi terus muncul bersama narasi korban, syahid, atau heroifikasi, maka ambang psikologis audiens terhadap kekerasan dapat menurun.",
            "Dorong kontra-narasi tematik yang membongkar glorifikasi syahid palsu dan kaitkan dengan risiko eskalasi pada audiens rentan.",
        ),
        "Doktrin Takfiri": (
            "dinilai menjadi fondasi ideologis karena membelah pihak secara biner dan mempermudah legitimasi permusuhan terhadap pihak yang dicap menyimpang.",
            "Jika dikombinasikan dengan delegitimasi sistem atau anti-moderasi, narasi ini berpotensi menjadi jembatan menuju rekrutmen dan ajakan lebih keras.",
            "Fokus pada evidensi takfiri, pemisahan identitas kami-mereka, dan siapkan klarifikasi teologis untuk mencegah normalisasi cap kafir/murtad.",
        ),
        "Propaganda Organisasi": (
            "dinilai penting karena berfungsi sebagai penguat identitas, pengulangan slogan, dan normalisasi simbol organisasi.",
            "Apabila terus berulang bersamaan dengan ajakan atau baiat, narasi ini dapat berperan sebagai payung legitimasi bagi agenda yang lebih operasional.",
            "Pantau simbol, slogan, dan konsistensi akun penyebar; bedakan antara pengulangan simbolik dan ajakan yang mulai mengarah ke tindakan.",
        ),
        "Delegitimasi Sistem Negara": (
            "dinilai sensitif karena mendorong ketidakpercayaan pada sistem dan dapat menjadi pintu masuk menuju propaganda anti-negara yang lebih tajam.",
            "Jika digabung dengan doktrinasi khilafah atau pembangkangan, isu ini berpotensi bergeser dari kritik sistem menjadi delegitimasi ideologis yang lebih keras.",
            "Pisahkan kritik biasa dari propaganda anti-sistem, lalu prioritaskan akun yang konsisten mengulang tema rezim thaghut, demokrasi kufur, atau negara gagal.",
        ),
        "Doktrinasi Khilafah": (
            "dinilai strategis karena menawarkan solusi tunggal dan dapat menyatukan berbagai keluhan sosial ke dalam kerangka ideologis alternatif.",
            "Jika terus dikawinkan dengan isu ketidakadilan, demokrasi gagal, atau penderitaan umat, narasi ini berpotensi menjadi pusat gravitasi ideologis akun multi-post.",
            "Identifikasi akun yang paling konsisten mengulang solusi khilafah, lalu ukur apakah narasi tersebut hanya slogan atau sudah terhubung dengan ajakan dan rekrutmen.",
        ),
        "Intoleransi Identitas": (
            "dinilai berbahaya karena memperkeras batas identitas dan berpotensi memperluas polarisasi terhadap kelompok atau simbol lain.",
            "Jika intensitasnya meningkat, narasi intoleransi dapat menjadi pemantik resonansi emosional dan membuka ruang bagi legitimasi permusuhan yang lebih luas.",
            "Pantau sasaran identitas yang berulang, cek potensi ujaran kebencian, dan siapkan kontra-narasi toleransi yang tetap proporsional secara operasional.",
        ),
        "Anti Moderasi / Ulama": (
            "dinilai penting karena menyerang figur moderat dan dapat menggerus otoritas rujukan keagamaan yang menahan eskalasi ekstrem.",
            "Jika terus dikaitkan dengan istilah sesat, proyek barat, atau ulama penguasa, narasi ini dapat memisahkan audiens dari saluran moderasi yang kredibel.",
            "Petakan figur yang paling sering diserang, identifikasi isu pemicunya, dan siapkan pembanding otoritatif untuk meluruskan tuduhan sesat atau anti-syariat.",
        ),
        "Importasi Konflik Global": (
            "dinilai signifikan karena memindahkan konflik luar ke ruang opini lokal dan sering dipakai sebagai bahan bakar emosi, solidaritas, dan justifikasi ideologis.",
            "Jika importasi konflik dipadukan dengan glorifikasi, ajakan, atau diksi kewajiban, narasi berpotensi menjadi pintu masuk eskalasi solidaritas menjadi mobilisasi.",
            "Pantau akun yang konsisten mengimpor konflik global, bedakan solidaritas biasa dari propaganda ideologis, dan cek hubungan isu luar dengan agenda domestik.",
        ),
        "Demolisi / Pembangkangan": (
            "dinilai kritis karena mulai menyentuh justifikasi pembangkangan, kekacauan, atau perubahan sistem di luar mekanisme normal.",
            "Jika pola ini semakin sering muncul bersama delegitimasi sistem atau ajakan, potensi pergeseran ke narasi pembangkangan yang lebih eksplisit perlu diwaspadai.",
            "Prioritaskan review manual, petakan akun paling agresif, dan cek apakah pembangkangan ditampilkan sebagai simbolik, emosional, atau mulai diarahkan menjadi seruan aksi.",
        ),
    }
    return mapping.get(issue_name, (
        "dinilai relevan karena menunjukkan konsistensi tema dan aktor pembawa isu yang perlu dibaca lebih dalam, bukan sekadar dihitung volumenya.",
        "Jika isu ini terus berulang dan didukung akun yang sama, peluang penguatan resonansi dan penyebaran lintas narasi tetap perlu dipantau.",
        "Lakukan telaah manual terhadap akun dominan, relasi utama, dan konteks penguat agar isu dapat dipahami sebagai pola, bukan hanya potongan posting.",
    ))


def _brief_compose_issue_assessment(issue_name: str, issue_df: pd.DataFrame, issue_accounts: pd.DataFrame, issue_edges: pd.DataFrame) -> dict:
    judgment, forecast, solve = _brief_issue_action_map(issue_name)
    high_risk_count = int((issue_df.get("final_risk_score", pd.Series(dtype=float)) >= 65).sum()) if not issue_df.empty else 0
    anomaly_count = int(((issue_df.get("anomali_flag", pd.Series(dtype=str)) == "Anomali") & (issue_df.get("priority_score", pd.Series(dtype=float)) >= 75)).sum()) if not issue_df.empty else 0
    ent_count = int(issue_df["entity_id"].nunique()) if (not issue_df.empty and "entity_id" in issue_df.columns) else 0
    top_account = "Belum ada akun dominan."
    if issue_accounts is not None and not issue_accounts.empty:
        row = issue_accounts.iloc[0]
        top_account = f"Akun dominan saat ini ialah {row['nama']} ({row['user_id']}) dengan avg risk {float(row['avg_risk']):.1f}% dan {int(row.get('priority_posts',0))} post prioritas."
    top_relation = "Belum ada relasi kuat pada threshold aktif."
    if issue_edges is not None and not issue_edges.empty:
        row = issue_edges.iloc[0]
        top_relation = f"Relasi kunci terlihat pada {row['akun_1']} ↔ {row['akun_2']} dengan similarity {float(row['similarity']):.2f}."
    early = [
        f"Narasi ini muncul pada {len(issue_df):,} posting yang dibawa {ent_count:,} entitas.",
        f"Terdapat {high_risk_count:,} posting high risk dan {anomaly_count:,} posting prioritas dengan engagement anomali pada isu ini.",
        top_relation,
    ]
    return {
        "judgement": f"Narasi {issue_name.lower()} {judgment}",
        "early_warning": early,
        "forecast": forecast,
        "problem_solving": solve,
        "top_account": top_account,
    }


def _rb_escape(text: object) -> str:
    txt = str(text or "")
    return (txt.replace("&", "&amp;")
               .replace("<", "&lt;")
               .replace(">", "&gt;")
               .replace("\n", "<br/>") )


def _rb_styles():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="RBTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=26, leading=31, textColor=colors.whitesmoke, alignment=TA_LEFT, spaceAfter=10))
    styles.add(ParagraphStyle(name="RBCoverSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=12.8, leading=17, textColor=colors.HexColor("#dbeafe"), spaceAfter=9))
    styles.add(ParagraphStyle(name="RBCoverMeta", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.5, leading=14, textColor=colors.HexColor("#cbd5e1")))
    styles.add(ParagraphStyle(name="RBSection", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.whitesmoke, spaceAfter=4))
    styles.add(ParagraphStyle(name="RBSectionSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6, leading=12.8, textColor=colors.HexColor("#cbd5e1"), spaceAfter=0))
    styles.add(ParagraphStyle(name="RBCardTitle", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=12.4, leading=15, textColor=colors.HexColor("#0f172a"), spaceAfter=6))
    styles.add(ParagraphStyle(name="RBCardBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2, textColor=colors.HexColor("#334155"), spaceAfter=2))
    styles.add(ParagraphStyle(name="RBCardBodyLight", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.0, textColor=colors.HexColor("#dbeafe"), spaceAfter=2))
    styles.add(ParagraphStyle(name="RBCardBodyDark", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2, textColor=colors.HexColor("#1f2937"), spaceAfter=2))
    styles.add(ParagraphStyle(name="RBKpiValue", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=18, leading=20, textColor=colors.whitesmoke, alignment=TA_CENTER, spaceAfter=3))
    styles.add(ParagraphStyle(name="RBKpiLabel", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=12, textColor=colors.HexColor("#dbeafe"), alignment=TA_CENTER, spaceAfter=2))
    styles.add(ParagraphStyle(name="RBKpiSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.5, leading=10.8, textColor=colors.HexColor("#cbd5e1"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="RBBullet", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.0, textColor=colors.HexColor("#1f2937"), leftIndent=10, bulletIndent=0, spaceAfter=2))
    styles.add(ParagraphStyle(name="RBMini", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.7, leading=11.2, textColor=colors.HexColor("#64748b"), spaceAfter=2))
    styles.add(ParagraphStyle(name="RBWhiteCenter", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=15.5, leading=18, textColor=colors.whitesmoke, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="RBSmallHeader", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=10.5, leading=12.2, textColor=colors.HexColor("#0f172a"), spaceAfter=4))
    return styles


def _rb_card(title: str, lines, width, styles, background="#f8fafc", border="#dbe4f0", title_color="#0f172a", body_style="RBCardBody", title_style="RBCardTitle", top_pad=12, bottom_pad=12, left_pad=12, right_pad=12):
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    flow = [Paragraph(f'<font color="{title_color}">{_rb_escape(title)}</font>', styles[title_style]), Spacer(1, 2)]
    for line in lines or []:
        if isinstance(line, (list, tuple)):
            for item in line:
                flow.append(Paragraph(f'• {_rb_escape(item)}', styles['RBBullet']))
        else:
            txt = str(line)
            if txt.strip().startswith('• '):
                flow.append(Paragraph(_rb_escape(txt), styles['RBBullet']))
            else:
                flow.append(Paragraph(_rb_escape(txt), styles[body_style]))
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor(background)),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor(border)),
        ('ROUNDEDCORNERS', [10,10,10,10]),
        ('LEFTPADDING', (0,0), (-1,-1), left_pad),
        ('RIGHTPADDING', (0,0), (-1,-1), right_pad),
        ('TOPPADDING', (0,0), (-1,-1), top_pad),
        ('BOTTOMPADDING', (0,0), (-1,-1), bottom_pad),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    return tbl


def _rb_kpi_card(label: str, value: str, sub: str, width: float, styles):
    from reportlab.platypus import Paragraph, Table, TableStyle
    from reportlab.lib import colors
    flow = [Paragraph(_rb_escape(label), styles['RBKpiLabel']), Paragraph(_rb_escape(value), styles['RBKpiValue']), Paragraph(_rb_escape(sub), styles['RBKpiSub'])]
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0f172a')),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor('#1e293b')),
        ('ROUNDEDCORNERS', [10,10,10,10]),
        ('LEFTPADDING', (0,0), (-1,-1), 10), ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 10), ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    return tbl


def _rb_section_banner(title: str, subtitle: str, styles):
    from reportlab.platypus import Paragraph, Table, TableStyle
    from reportlab.lib import colors
    data = [[Paragraph(f'<font color="#ffffff"><b>{_rb_escape(title)}</b></font>', styles['RBSection'])], [Paragraph(f'<font color="#dbeafe">{_rb_escape(subtitle)}</font>', styles['RBSectionSub'])]]
    tbl = Table(data, colWidths=[510])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0b1630')),
        ('LINEBELOW', (0,1), (-1,1), 4, colors.HexColor('#991b1b')),
        ('LEFTPADDING', (0,0), (-1,-1), 16),
        ('RIGHTPADDING', (0,0), (-1,-1), 16),
        ('TOPPADDING', (0,0), (-1,-1), 12),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
    ]))
    return tbl


def _rb_table_block(title: str, headers, rows, widths, styles, note: str | None = None):
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    data = [headers] + rows
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8.6),
        ('GRID', (0,0), (-1,-1), 0.45, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8fafc'), colors.HexColor('#eef2f7')]),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    block = [_rb_card(title, [note] if note else [], 510, styles, background='#ffffff', border='#dbe4f0', body_style='RBMini', top_pad=8, bottom_pad=6)]
    block.append(Spacer(1, 6))
    block.append(tbl)
    return block


def _rb_cover_page_story(dataset_name: str, period_label: str, styles):
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib import colors
    story = [Spacer(1, 64)]
    story += [Paragraph('ANALISIS NARASI RADIKAL DIGITAL', styles['RBTitle'])]
    story += [Paragraph('Hasil Analisis Narasi Radikal Digital Berbasis Sistem Analitik', styles['RBCoverSub'])]
    story += [Spacer(1, 14)]
    story += [Paragraph('<font size="28"><b>INTEL BRIEF</b></font>', styles['RBTitle'])]
    story += [Paragraph('Produk strategis untuk paparan pimpinan', styles['RBCoverSub'])]
    story += [Spacer(1, 22)]
    left = _rb_card('Profil Analisis', [f'Dataset: {dataset_name}', f'Periode analisis: {period_label}', 'Sumber data: unggahan operator / dashboard'], 246, styles, background='#101d39', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')
    right = _rb_card('Karakter Produk', ['Laporan disusun secara strategis dan terstruktur: executive warning, situasi 5W+1H, judgement intelijen, early warning, forecasting, problem solving, watchlist akun, dan lampiran singkat.', 'Angka dipilih seperlunya; interpretasi, arah perkembangan, dan rekomendasi menjadi isi utama brief.'], 246, styles, background='#101d39', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')
    grid = Table([[left, right]], colWidths=[250,250])
    grid.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [grid, Spacer(1, 22)]
    meta = Table([[Paragraph('Badan Intelijen Negara<br/><font size="9">'+_rb_escape(datetime.now().strftime('Jakarta, %d %B %Y'))+'</font>', styles['RBCoverMeta'])]], colWidths=[510])
    meta.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#0c1630')),('BOX',(0,0),(-1,-1),0.8,colors.HexColor('#1e293b')),('LEFTPADDING',(0,0),(-1,-1),14),('RIGHTPADDING',(0,0),(-1,-1),14),('TOPPADDING',(0,0),(-1,-1),12),('BOTTOMPADDING',(0,0),(-1,-1),12)]))
    story += [meta, PageBreak()]
    return story


def _rb_sistematika_story(styles):
    from reportlab.platypus import Spacer, PageBreak, Table, TableStyle, Paragraph
    from reportlab.lib import colors
    items = [
        ('1', 'Executive Warning', 'Peringatan utama, judgement inti, dan titik perhatian pimpinan.'),
        ('2', 'Situasi 5W+1H Strategis', 'What, Who, When, Where, Why, How yang diperdalam dengan makna analitis.'),
        ('3', 'Narasi Prioritas', 'Per isu: ringkasan, judgement, early warning, forecasting, dan opsi tindak.'),
        ('4', 'Akun dan Jejaring Prioritas', 'Watchlist, relasi kunci, dan pembacaan singkat jejaring.'),
        ('5', 'Implikasi dan Tindak Lanjut', 'Arah monitoring, review manual, kontra-narasi, dan pendalaman.'),
        ('6', 'Lampiran Singkat', 'Konten prioritas dan evidensi singkat untuk mendukung paparan.'),
    ]
    story = [_rb_section_banner('Sistematika', 'Alur ringkas, terstruktur, dan strategis untuk kebutuhan paparan pimpinan.', styles), Spacer(1, 14)]
    rows=[]
    for num, title, desc in items:
        num_box = Table([[Paragraph(f'<font color="#ffffff"><b>{num}</b></font>', styles['RBWhiteCenter'])]], colWidths=[36], rowHeights=[36])
        num_box.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#1d4ed8')),('BOX',(0,0),(-1,-1),0.8,colors.HexColor('#1e40af')),('ROUNDEDCORNERS',[8,8,8,8]),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
        body = Table([[Paragraph(_rb_escape(title), styles['RBSmallHeader'])],[Paragraph(_rb_escape(desc), styles['RBCardBody'])]], colWidths=[450])
        body.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.white),('BOX',(0,0),(-1,-1),0.8,colors.HexColor('#dbe4f0')),('ROUNDEDCORNERS',[10,10,10,10]),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),9)]))
        row = Table([[num_box, body]], colWidths=[46,460])
        row.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),10)]))
        rows.append(row)
    story += rows + [PageBreak()]
    return story


def _rb_warning_story(intel: dict, df_all: pd.DataFrame, account_summary: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import Spacer, Table, TableStyle, PageBreak
    from reportlab.lib import colors
    top_narr = df_all['semantic_label'].value_counts().head(3)
    critical_count = int((df_all['risk_level'] == 'Kritis').sum()) if 'risk_level' in df_all.columns else 0
    prio_count = int((df_all['priority_score'] >= 75).sum()) if 'priority_score' in df_all.columns else 0
    high_risk_count = int((df_all['final_risk_score'] >= 65).sum()) if 'final_risk_score' in df_all.columns else 0
    total_entities = int(df_all['entity_id'].nunique()) if 'entity_id' in df_all.columns else int(df_all['user_id'].nunique())
    story = [_rb_section_banner('Executive Warning', intel.get('warning','Ringkasan peringatan'), styles), Spacer(1, 12)]
    alert = Table([[Paragraph('<font color="#7f1d1d"><b>Warning Utama</b></font>', styles['RBCardTitle'])],[Paragraph(_rb_escape(intel.get('warning','-')), styles['RBCardBody'])]], colWidths=[510])
    alert.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#fff7ed')),('BOX',(0,0),(-1,-1),0.9,colors.HexColor('#fed7aa')),('LEFTPADDING',(0,0),(-1,-1),14),('RIGHTPADDING',(0,0),(-1,-1),14),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10)]))
    story += [alert, Spacer(1, 10)]
    kpi_row = Table([[
        _rb_kpi_card('Total Post', f"{len(df_all):,}", 'baris dianalisis', 121, styles),
        _rb_kpi_card('Entitas', f"{total_entities:,}", 'akun / entitas', 121, styles),
        _rb_kpi_card('High Risk', f"{high_risk_count:,}", 'post berisiko tinggi', 121, styles),
        _rb_kpi_card('Prioritas', f"{prio_count:,}", 'konten investigasi', 121, styles),
    ]], colWidths=[121,121,121,121])
    kpi_row.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [kpi_row, Spacer(1, 10)]
    nar_lines = [f"{idx}: {val} posting" for idx, val in top_narr.items()] or ['Belum ada narasi dominan.']
    acc_lines = ['Belum ada akun menonjol.']
    if account_summary is not None and not account_summary.empty:
        acc_lines = [f"{row['nama']} ({row['user_id']}) | avg risk {float(row['avg_risk']):.1f}% | narasi {row.get('dominant_narrative','-')}" for _, row in account_summary.head(3).iterrows()]
    story += [
        _rb_card('Judgement Intelijen', intel.get('analysis_lines', [])[:2], 510, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'),
        Spacer(1, 8),
        _rb_card('Narasi Dominan & Aktor Kunci', ['Narasi dominan:'] + nar_lines + ['Aktor kunci:'] + acc_lines + [f'Periode pemantauan: {period_label}', f'Kritis: {critical_count:,} post | Prioritas: {prio_count:,} post.'], 510, styles),
        Spacer(1, 8),
        _rb_card('Makna Strategis', ['Ringkasan ini menempatkan angka sebagai indikator pendukung. Fokus utama paparan adalah arah narasi, aktor pembawa isu, kombinasi tema, dan potensi eskalasi menuju mobilisasi atau normalisasi propaganda.'], 510, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'),
        PageBreak(),
    ]
    return story


def _rb_5w1h_story(intel: dict, styles):
    from reportlab.platypus import Spacer, PageBreak, Table, TableStyle
    five = intel.get('fivew1h', {})
    story = [_rb_section_banner('Situasi 5W + 1H Strategis', 'Struktur dasar paparan yang diperdalam dengan judgement, early warning, forecasting, dan opsi problem solving.', styles), Spacer(1, 12)]
    # empat blok inti agar tidak sempit
    core_left = _rb_card('What & Why', [f"What: {five.get('What','-')}", f"Why: {five.get('Why','-')}"] , 250, styles)
    core_right = _rb_card('Who, When & Where', [f"Who: {five.get('Who','-')}", f"When: {five.get('When','-')}", f"Where: {five.get('Where','-')}"] , 250, styles)
    story += [Table([[core_left, core_right]], colWidths=[250,250]), Spacer(1, 8)]
    story += [
        _rb_card('How / Pola Penyebaran', [five.get('How','-')], 510, styles), Spacer(1, 8),
        _rb_card('Judgement', intel.get('analysis_lines', [])[:1], 510, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'), Spacer(1, 8),
        _rb_card('Early Warning', ['Pantau pengulangan akun dominan, relasi antarakun yang konsisten, dan kemunculan narasi campuran. Jika isu yang awalnya ideologis mulai dipadukan dengan ajakan, glorifikasi, atau rekrutmen, maka tingkat perhatian perlu dinaikkan.'], 510, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'), Spacer(1, 8),
        _rb_card('Forecasting', ['Dalam periode pemantauan berikutnya, isu yang dibawa akun dominan dan diperkuat relasi jaringan berpotensi tetap bertahan atau bergeser menjadi tema yang lebih operasional. Forecast ini bersifat indikatif dan tetap perlu diverifikasi melalui review manual.'], 510, styles), Spacer(1, 8),
        _rb_card('Problem Solving', ['Gunakan halaman ini sebagai jembatan antara data analitik dan keputusan operasional: tetapkan watchlist akun, prioritaskan evidensi yang relevan, dan susun bahan biltus berdasarkan isu yang paling konsisten serta paling potensial berkembang.'], 510, styles), PageBreak(),
    ]
    return story


def _rb_issue_story(section: dict, period_label: str, idx: int, styles):
    from reportlab.platypus import Spacer, Table, TableStyle, PageBreak
    issue_df = section['issue_df']
    issue_accounts = section['issue_accounts']
    issue_edges = section['issue_edges']
    assess = _brief_compose_issue_assessment(section['issue_name'], issue_df, issue_accounts, issue_edges)
    entity_count = int(issue_df['entity_id'].nunique()) if 'entity_id' in issue_df.columns else int(issue_df['user_id'].nunique())
    query_text = shorten(section.get('query','-'), width=220, placeholder='…')
    top_acc = ['Belum ada akun dominan pada isu ini.']
    if issue_accounts is not None and not issue_accounts.empty:
        top_acc = [f"{row['nama']} ({row['user_id']}) | avg risk {float(row['avg_risk']):.1f}% | prioritas {int(row.get('priority_posts',0))}" for _, row in issue_accounts.head(3).iterrows()]
    top_edge = ['Belum ada relasi kuat pada threshold aktif.']
    if issue_edges is not None and not issue_edges.empty:
        top_edge = [f"{row['akun_1']} ↔ {row['akun_2']} | similarity {float(row['similarity']):.2f} | pairs {int(row.get('pair_count',0))}" for _, row in issue_edges.head(3).iterrows()]
    story = [_rb_section_banner(f'Perkembangan Narasi Prioritas {idx}', section['issue_name'], styles), Spacer(1, 10)]
    story += [
        _rb_card('Ikhtisar Isu', [f'Periode: {period_label}', f'Posting: {len(issue_df):,} | Entitas: {entity_count:,}', f'Dasar identifikasi: {query_text}'], 510, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'),
        Spacer(1, 8),
        _rb_card('Judgement Intelijen', [assess['judgement']], 510, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'),
        Spacer(1, 8),
        _rb_card('Early Warning', assess['early_warning'], 510, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'),
        Spacer(1, 8),
        _rb_card('Forecasting', [assess['forecast']], 510, styles),
        Spacer(1, 8),
        _rb_card('Problem Solving', [assess['problem_solving']], 510, styles),
        Spacer(1, 8),
        Table([[_rb_card('Akun Menonjol', top_acc, 250, styles), _rb_card('Relasi Kunci', top_edge, 250, styles)]], colWidths=[250,250]),
        PageBreak(),
    ]
    return story


def _rb_momentum_story(df_all: pd.DataFrame, styles):
    from reportlab.platypus import Spacer, PageBreak
    momentum_insight = build_momentum_insight(df_all)
    story = [_rb_section_banner('Eksploitasi Momentum', 'Layer intelijen untuk membaca isu berdasarkan momentum, bukan hanya volume narasi.', styles), Spacer(1, 10)]
    story += [_rb_card('Ringkasan Momentum', build_momentum_intel_brief_lines(df_all, momentum_insight), 510, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'), Spacer(1, 8)]
    mc = momentum_insight.get('momentum_counts', pd.DataFrame())
    rows = []
    if mc is not None and not mc.empty:
        for _, row in mc.head(8).iterrows():
            rows.append([shorten(str(row['momentum']), 22, placeholder='…'), shorten(str(row['jenis_momentum']), 16, placeholder='…'), str(int(row['jumlah_post'])), str(int(row['entitas'])), f"{float(row['avg_risk']):.1f}%"])
    else:
        rows.append(['-','-','-','-','-'])
    story += _rb_table_block('Momentum Dominan', ['Momentum','Jenis','Post','Entitas','Avg Risk'], rows, [180,100,60,70,90], styles, note='Tabel ini membantu melihat momentum mana yang paling sering ditunggangi narasi.')
    story += [PageBreak()]
    return story

def _rb_account_network_story(account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import Spacer, PageBreak
    story = [_rb_section_banner('Akun dan Jejaring Prioritas', f'Snapshot periode {period_label}', styles), Spacer(1, 10)]
    story += [_rb_card('Pembacaan Strategis', ['Watchlist di bawah ini dimaksudkan untuk memudahkan pimpinan melihat aktor utama. Relasi jaringan dipakai sebagai konteks hubungan, bukan sebagai dasar tunggal penilaian.', 'Fokuskan pendalaman pada akun dengan avg risk tinggi, post prioritas berulang, dan pasangan relasi yang konsisten muncul.'], 510, styles), Spacer(1, 8)]
    watch_rows = []
    if account_summary is not None and not account_summary.empty:
        for _, row in account_summary.head(8).iterrows():
            watch_rows.append([shorten(str(row['nama']), 24, placeholder='…'), str(row['user_id']), shorten(str(row.get('dominant_narrative','-')), 24, placeholder='…'), f"{float(row['avg_risk']):.1f}%", str(int(row.get('priority_posts',0)))])
    else:
        watch_rows.append(['-','-','-','-','-'])
    story += _rb_table_block('Watchlist Akun', ['Akun','UID/Entitas','Narasi Dominan','Avg Risk','Priority'], watch_rows, [120,90,150,70,80], styles, note='Akun dipilih berdasarkan kombinasi avg risk, post prioritas, dan konsistensi narasi.')
    story += [Spacer(1, 10)]
    edge_rows_out = []
    if edge_rows is not None and not edge_rows.empty:
        for _, row in edge_rows.head(8).iterrows():
            edge_rows_out.append([shorten(str(row['akun_1']), 22, placeholder='…'), shorten(str(row['akun_2']), 22, placeholder='…'), f"{float(row['similarity']):.2f}", str(int(row.get('pair_count',0))), shorten(str(row.get('shared_terms','-')), 26, placeholder='…')])
    else:
        edge_rows_out.append(['-','-','-','-','-'])
    story += _rb_table_block('Relasi Jejaring Prioritas', ['Akun 1','Akun 2','Similarity','Pairs','Shared Terms'], edge_rows_out, [110,110,70,55,165], styles, note='Pasangan relasi ini membantu membaca kedekatan narasi dan potensi penguatan antar akun.')
    story += [PageBreak()]
    return story


def _rb_followup_story(intel: dict, recommendations: list[str], styles):
    from reportlab.platypus import Spacer, PageBreak, Table
    story = [_rb_section_banner('Implikasi dan Tindak Lanjut', 'Arah tindakan operasional dan poin atensi pimpinan', styles), Spacer(1, 10)]
    story += [
        _rb_card('Implikasi Intelijen', intel.get('analysis_lines', [])[:3], 510, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'), Spacer(1, 8),
        Table([[_rb_card('Tindak Lanjut Utama', intel.get('follow_up', [])[:3], 250, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'), _rb_card('Aksi Operasional', recommendations[:4], 250, styles)]], colWidths=[250,250]), Spacer(1, 8),
        _rb_card('Catatan Penggunaan', ['Brief ini dipakai sebagai produk paparan dan arahan awal. Keputusan final tetap memerlukan review manual pada evidensi utama, terutama untuk akun, posting, dan relasi yang paling menonjol.', 'False positive control harus dibaca berdampingan dengan indikator kuat sehingga operator tidak menilai hasil sistem secara mekanis.'], 510, styles), Spacer(1, 8),
        Table([[_rb_card('Monitoring', ['Pantau kontinuitas isu dan akun yang berulang.'], 120, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'), _rb_card('Review Manual', ['Validasi posting prioritas dan relasi terkuat.'], 120, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'), _rb_card('Kontra Narasi', ['Susun respons tematik sesuai narasi dominan.'], 120, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'), _rb_card('Pendalaman', ['Dalami akun kunci dan pergeseran tema antar-post.'], 120, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')]], colWidths=[120,120,120,120]),
        PageBreak(),
    ]
    return story


def _rb_watchlist_story(top_posts: pd.DataFrame, styles):
    from reportlab.platypus import Spacer, PageBreak
    story = [_rb_section_banner('Lampiran Singkat', 'Konten prioritas untuk mendukung paparan dan memudahkan pendalaman cepat.', styles), Spacer(1, 10)]
    if top_posts is None or top_posts.empty:
        story += [_rb_card('Konten Prioritas', ['Belum ada konten prioritas yang dapat ditampilkan.'], 510, styles)]
        return story
    for _, row in top_posts.head(8).iterrows():
        title = f"{row.get('nama','-')} | {row.get('semantic_label','-')} | Risk {float(row.get('final_risk_score',0)):.1f}%"
        excerpt = shorten(str(row.get('isi_postingan','-')), width=260, placeholder='…')
        det = shorten(str(row.get('alasan_deteksi','-')), width=180, placeholder='…')
        story += [_rb_card(title, [excerpt, f'Indikator Sistem: {det}'], 510, styles), Spacer(1, 8)]
    story += [PageBreak()]
    return story


def _create_intelligence_brief_pdf_report_reportlab(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    period_label: str,
) -> bytes:
    from reportlab.platypus import SimpleDocTemplate
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    buffer = io.BytesIO()
    styles = _rb_styles()
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=3)
    top_posts = df_all.sort_values(['priority_score','final_risk_score','total_engagement'], ascending=False).head(8).copy() if df_all is not None and not df_all.empty else pd.DataFrame()
    recommendations = build_strategic_recommendations(df_all, account_summary, edge_rows)
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.25*cm, rightMargin=1.25*cm, topMargin=1.05*cm, bottomMargin=1.05*cm)

    def on_first_page(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(colors.HexColor('#08111f'))
        canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#0c1630'))
        canvas.rect(22, 34, w-44, h-68, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#991b1b'))
        canvas.rect(22, h-118, w-44, 10, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#2563eb'))
        canvas.rect(22, h-132, w-44, 7, fill=1, stroke=0)
        canvas.restoreState()

    def on_later_pages(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(colors.white)
        canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#0f172a'))
        canvas.rect(0, h-34, w, 34, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#991b1b'))
        canvas.rect(0, h-39, w, 5, fill=1, stroke=0)
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawRightString(w-28, 18, f'Halaman {canvas.getPageNumber()}')
        canvas.restoreState()

    story = []
    story += _rb_cover_page_story(dataset_name, period_label, styles)
    story += _rb_sistematika_story(styles)
    story += _rb_warning_story(intel, df_all, account_summary, period_label, styles)
    story += _rb_5w1h_story(intel, styles)
    for idx, section in enumerate(issue_sections, start=1):
        story += _rb_issue_story(section, period_label, idx, styles)
    story += _rb_momentum_story(df_all, styles)
    story += _rb_account_network_story(account_summary, edge_rows, period_label, styles)
    story += _rb_followup_story(intel, recommendations, styles)
    story += _rb_watchlist_story(top_posts, styles)
    doc.build(story, onFirstPage=on_first_page, onLaterPages=on_later_pages)
    buffer.seek(0)
    return buffer.getvalue()

def create_intelligence_brief_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    period_label: str,
) -> bytes:
    if HAS_REPORTLAB:
        try:
            return _create_intelligence_brief_pdf_report_reportlab(
                dataset_name=dataset_name,
                df_all=df_all,
                account_summary=account_summary,
                edge_rows=edge_rows,
                period_label=period_label,
            )
        except Exception:
            pass

    buffer = io.BytesIO()
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=3)
    top_posts = df_all.sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False).head(8).copy() if df_all is not None and not df_all.empty else pd.DataFrame()

    with PdfPages(buffer) as pdf:
        _pdf_save_fig(pdf, _pdf_make_brief_cover_page(dataset_name, period_label))
        _pdf_save_fig(pdf, _pdf_make_brief_sistematika_page())
        _pdf_save_fig(pdf, _pdf_make_warning_summary_page(intel, df_all, account_summary, period_label))
        _pdf_save_fig(pdf, _pdf_make_5w1h_cards_page(intel.get("fivew1h", {})))
        try:
            _pdf_save_fig(pdf, _pdf_make_momentum_summary_page(build_momentum_insight(df_all), period_label))
        except Exception:
            pass
        for idx, section in enumerate(issue_sections, start=1):
            _pdf_save_fig(pdf, _pdf_make_issue_story_page(section, period_label, idx))
        _pdf_save_fig(pdf, _pdf_make_network_priority_page(account_summary, edge_rows, period_label))
        _pdf_save_fig(pdf, _pdf_make_followup_action_page(intel, build_strategic_recommendations(df_all, account_summary, edge_rows)))
        _pdf_save_fig(pdf, _pdf_make_content_watchlist_page(top_posts))

    buffer.seek(0)
    return buffer.getvalue()


def build_similarity_threshold_comparison(feature_matrix, df_posts: pd.DataFrame, thresholds: List[float], id_col: str = "entity_id") -> pd.DataFrame:
    if df_posts is None or df_posts.empty or len(df_posts) < 2:
        return pd.DataFrame(columns=["threshold", "jumlah_node", "jumlah_edge", "avg_similarity", "max_similarity", "pasangan_post_mirip"])
    sim = cosine_similarity(feature_matrix)
    posts_by_entity = df_posts.groupby(id_col).apply(lambda x: x.index.tolist()).to_dict()
    entity_ids = list(posts_by_entity.keys())
    rows = []
    for threshold in thresholds:
        node_set = set()
        edge_count = 0
        qualifying_scores = []
        qualifying_pairs = 0
        for i in range(len(entity_ids)):
            for j in range(i + 1, len(entity_ids)):
                u = entity_ids[i]
                v = entity_ids[j]
                idx_u = posts_by_entity[u]
                idx_v = posts_by_entity[v]
                if not idx_u or not idx_v:
                    continue
                pair_sims = sim[np.ix_(idx_u, idx_v)]
                qualifying = pair_sims[pair_sims >= threshold]
                if qualifying.size > 0:
                    edge_count += 1
                    node_set.update([u, v])
                    qualifying_scores.extend(qualifying.tolist())
                    qualifying_pairs += int(qualifying.size)
        rows.append({
            "threshold": threshold,
            "jumlah_node": len(node_set),
            "jumlah_edge": edge_count,
            "avg_similarity": float(np.mean(qualifying_scores)) if qualifying_scores else 0.0,
            "max_similarity": float(np.max(qualifying_scores)) if qualifying_scores else 0.0,
            "pasangan_post_mirip": qualifying_pairs,
        })
    return pd.DataFrame(rows)


def build_topic_filtered_view(df_source: pd.DataFrame, edge_df: pd.DataFrame, selected_topic: str):
    if selected_topic == "Semua Narasi" or df_source.empty:
        return df_source.copy(), edge_df.copy()
    posts = df_source[df_source["semantic_label"].astype(str) == str(selected_topic)].copy()
    if edge_df is None or edge_df.empty:
        return posts, pd.DataFrame()
    relevant_entities = set(posts["entity_id"].astype(str).tolist())
    edges = edge_df[
        edge_df["uid_1"].astype(str).isin(relevant_entities) |
        edge_df["uid_2"].astype(str).isin(relevant_entities)
    ].copy()
    return posts, edges

def build_sna_bundle_for_posts(
    posts_df: pd.DataFrame,
    feature_matrix_all,
    threshold: float,
    total_posts_map: Dict[str, int],
    radical_posts_map: Dict[str, int],
    user_keyword_map: Dict[str, List[str]],
    account_profile_map: Dict[str, Dict[str, object]],
    max_edges_per_node: int,
    min_pair_count_visual: int,
):
    edge_rows_local = pd.DataFrame(columns=["akun_1", "akun_2", "similarity", "relation", "pair_count", "shared_terms"])
    edge_rows_visual_local = pd.DataFrame(columns=["akun_1", "akun_2", "similarity", "relation", "pair_count", "shared_terms"])
    G_local = nx.Graph()
    G_visual_local = nx.Graph()
    account_clusters_local = {}

    if posts_df is None or posts_df.empty or len(posts_df) < 2:
        return G_local, G_visual_local, edge_rows_local, edge_rows_visual_local, account_clusters_local

    row_positions = posts_df["_row_pos"].astype(int).tolist() if "_row_pos" in posts_df.columns else list(range(len(posts_df)))
    feature_subset = feature_matrix_all[row_positions]
    df_posts_local = posts_df[["entity_id", "entity_name", "entity_label", "clean_text", "semantic_label"]].reset_index(drop=True)
    G_local = build_similarity_graph(
        feature_subset,
        df_posts_local,
        threshold=threshold,
        total_posts_map=total_posts_map,
        radical_posts_map=radical_posts_map,
        user_keyword_map=user_keyword_map,
        account_profile_map=account_profile_map,
        id_col="entity_id",
        name_col="entity_name",
        label_col="entity_label",
    )
    if G_local.number_of_nodes() > 0:
        account_clusters_local = {uid: int(G_local.nodes[uid].get("cluster_id", 0)) for uid in G_local.nodes()}
        G_visual_local = prune_graph_for_visualization(G_local, max_edges_per_node=max_edges_per_node, min_pair_count=min_pair_count_visual)
        edge_rows_local = pd.DataFrame([
            {
                "akun_1": G_local.nodes[u].get("label", u),
                "akun_2": G_local.nodes[v].get("label", v),
                "uid_1": u,
                "uid_2": v,
                "similarity": data.get("weight", 0),
                "mean_similarity": data.get("mean_weight", 0),
                "relation": data.get("relation", "-"),
                "pair_count": data.get("pair_count", 0),
                "shared_terms": data.get("shared_terms", "-"),
                "shared_narratives": data.get("shared_narratives", "-"),
            }
            for u, v, data in G_local.edges(data=True)
        ]).sort_values(["similarity", "pair_count"], ascending=False)
        edge_rows_visual_local = pd.DataFrame([
            {
                "akun_1": G_visual_local.nodes[u].get("label", u),
                "akun_2": G_visual_local.nodes[v].get("label", v),
                "uid_1": u,
                "uid_2": v,
                "similarity": data.get("weight", 0),
                "mean_similarity": data.get("mean_weight", 0),
                "relation": data.get("relation", "-"),
                "pair_count": data.get("pair_count", 0),
                "shared_terms": data.get("shared_terms", "-"),
                "shared_narratives": data.get("shared_narratives", "-"),
            }
            for u, v, data in G_visual_local.edges(data=True)
        ]).sort_values(["similarity", "pair_count"], ascending=False)
    return G_local, G_visual_local, edge_rows_local, edge_rows_visual_local, account_clusters_local

def summarize_entities_from_posts(posts_df: pd.DataFrame) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    summary = (
        posts_df.groupby(["entity_id", "entity_name"], as_index=False)
        .agg(
            total_posts=("post_id", "count"),
            high_risk_posts=("indikator_radikal_final", "sum"),
            priority_posts=("prioritas_flag", "sum"),
            avg_risk=("final_risk_score", "mean"),
            max_risk=("final_risk_score", "max"),
            total_engagement=("total_engagement", "sum"),
            dominant_narrative=("semantic_label", lambda x: Counter(x.astype(str)).most_common(1)[0][0] if len(x) > 0 else "-"),
            source_uid_count=("user_id", "nunique"),
        )
        .rename(columns={"entity_id": "entitas_id", "entity_name": "nama"})
        .sort_values(["avg_risk", "priority_posts", "total_engagement"], ascending=False)
    )
    return summary


def prepare_post_drilldown_table(posts_df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    temp = posts_df.copy().sort_values(
        ["priority_score", "final_risk_score", "total_engagement"],
        ascending=False,
    )
    temp["preview_postingan"] = temp["isi_postingan"].astype(str).apply(lambda x: shorten(x, width=160, placeholder="..."))
    columns = [
        "entity_name", "user_id", "post_id", "preview_postingan", "semantic_label",
        "final_risk_score", "priority_score", "anomali_flag", "total_engagement",
        "content_type", "is_repost", "alasan_deteksi",
    ]
    existing = [c for c in columns if c in temp.columns]
    return temp[existing].head(limit).rename(columns={"entity_name": "nama"})


def prepare_evidence_table(posts_df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    temp = posts_df.copy().sort_values(
        ["final_risk_score", "priority_score", "total_engagement"],
        ascending=False,
    )
    temp["preview_postingan"] = temp["isi_postingan"].astype(str).apply(lambda x: shorten(x, width=140, placeholder="..."))
    columns = [
        "entity_name", "user_id", "preview_postingan", "lexicon_hits_str", "anti_hits_str",
        "reporting_hits_str", "quote_hits_str", "negation_hits_str", "semantic_label",
        "rule_score", "indobert_score", "semantic_score", "final_risk_score", "priority_score",
        "alasan_deteksi",
    ]
    existing = [c for c in columns if c in temp.columns]
    return temp[existing].head(limit).rename(columns={"entity_name": "nama"})


def filter_edge_subset(edge_df: pd.DataFrame, entity_ids: List[str] | None = None, exact_pair: Tuple[str, str] | None = None, limit: int = 20) -> pd.DataFrame:
    if edge_df is None or edge_df.empty:
        return pd.DataFrame()
    temp = edge_df.copy()
    if exact_pair:
        a, b = map(str, exact_pair)
        temp = temp[
            ((temp["uid_1"].astype(str) == a) & (temp["uid_2"].astype(str) == b)) |
            ((temp["uid_1"].astype(str) == b) & (temp["uid_2"].astype(str) == a))
        ]
    elif entity_ids:
        entity_set = set(map(str, entity_ids))
        temp = temp[
            temp["uid_1"].astype(str).isin(entity_set) &
            temp["uid_2"].astype(str).isin(entity_set)
        ]
    if temp.empty:
        return temp
    return temp.sort_values(["similarity", "pair_count"], ascending=False).head(limit)


def render_strategy_drilldown(
    title: str,
    summary_text: str,
    posts_df: pd.DataFrame,
    account_summary_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    focus_entity_ids: List[str] | None = None,
    exact_pair: Tuple[str, str] | None = None,
):
    if posts_df is None:
        posts_df = pd.DataFrame()

    focus_ids = list(map(str, focus_entity_ids)) if focus_entity_ids else sorted(set(posts_df.get("entity_id", pd.Series(dtype=str)).astype(str).tolist()))
    account_subset = pd.DataFrame()
    if account_summary_df is not None and not account_summary_df.empty and focus_ids:
        account_subset = account_summary_df[account_summary_df["user_id"].astype(str).isin(focus_ids)].copy()
    if account_subset.empty:
        account_subset = summarize_entities_from_posts(posts_df)

    edge_subset = filter_edge_subset(edge_df, entity_ids=focus_ids, exact_pair=exact_pair, limit=20)
    evidence_subset = prepare_evidence_table(posts_df, limit=20)
    post_subset = prepare_post_drilldown_table(posts_df, limit=20)

    n_entities = account_subset["nama"].nunique() if not account_subset.empty and "nama" in account_subset.columns else len(focus_ids)
    n_posts = len(posts_df)
    avg_risk = float(posts_df["final_risk_score"].mean()) if n_posts > 0 else 0.0
    top_entity = account_subset.iloc[0]["nama"] if not account_subset.empty else "-"

    with st.expander(title, expanded=False):
        st.markdown(summary_text)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entitas terkait", int(n_entities))
        m2.metric("Posting terkait", int(n_posts))
        m3.metric("Avg risk", f"{avg_risk:.1f}%")
        m4.metric("Akun utama", str(top_entity))

        tab_a, tab_b, tab_c, tab_d = st.tabs(["Akun terkait", "Posting terkait", "Relasi jaringan", "Evidensi"])
        with tab_a:
            if account_subset.empty:
                st.info("Tidak ada akun terkait untuk ditampilkan.")
            else:
                cols = [c for c in [
                    "nama", "user_id", "total_posts", "high_risk_posts", "priority_posts",
                    "avg_risk", "max_risk", "dominant_narrative", "narrative_diversity",
                    "source_uid_count"
                ] if c in account_subset.columns]
                st.dataframe(account_subset[cols], use_container_width=True, hide_index=True)

        with tab_b:
            if post_subset.empty:
                st.info("Tidak ada posting terkait.")
            else:
                st.dataframe(post_subset, use_container_width=True, hide_index=True)

        with tab_c:
            if edge_subset.empty:
                st.info("Belum ada relasi jaringan yang relevan untuk subset ini.")
            else:
                cols = [c for c in [
                    "akun_1", "akun_2", "similarity", "mean_similarity", "relation",
                    "pair_count", "shared_terms", "shared_narratives"
                ] if c in edge_subset.columns]
                st.dataframe(edge_subset[cols], use_container_width=True, hide_index=True)

        with tab_d:
            if evidence_subset.empty:
                st.info("Belum ada evidensi terstruktur untuk subset ini.")
            else:
                st.dataframe(evidence_subset, use_container_width=True, hide_index=True)


# ============================================================
# MODEL HELPERS
# ============================================================
def indo_sentiment_predict(texts, tokenizer, model, id2label):
    n_items = len(texts)
    if tokenizer is None or model is None:
        return {
            "label": [None] * n_items,
            "score": [None] * n_items,
            "negative_prob": [0.0] * n_items,
            "neutral_prob": [0.0] * n_items,
            "positive_prob": [0.0] * n_items,
        }

    all_labels, all_scores = [], []
    all_negative, all_neutral, all_positive = [], [], []
    device = "cuda" if (hasattr(torch, "cuda") and torch.cuda.is_available()) else "cpu"
    model.to(device)

    label_lookup = {}
    for key, value in id2label.items():
        label_lookup[str(key)] = str(value).lower()
        label_lookup[str(value)] = str(value).lower()

    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

        for p in probs:
            idx = int(np.argmax(p))
            label = id2label.get(str(idx), id2label.get(idx, str(idx)))
            all_labels.append(str(label).lower())
            all_scores.append(float(p[idx]))

            neg = neu = pos = 0.0
            for j, prob in enumerate(p):
                mapped = label_lookup.get(str(j), str(id2label.get(j, j)).lower())
                if mapped == "negative":
                    neg = float(prob)
                elif mapped == "neutral":
                    neu = float(prob)
                elif mapped == "positive":
                    pos = float(prob)
            all_negative.append(neg)
            all_neutral.append(neu)
            all_positive.append(pos)

    return {
        "label": all_labels,
        "score": all_scores,
        "negative_prob": all_negative,
        "neutral_prob": all_neutral,
        "positive_prob": all_positive,
    }


@st.cache_data(show_spinner=False)
def build_prototype_lists() -> Tuple[List[str], List[str], List[str]]:
    radical_texts, radical_labels = [], []
    for label, texts in RADICAL_PROTOTYPE_GROUPS.items():
        for text in texts:
            radical_texts.append(preprocess_text(text))
            radical_labels.append(label)
    anti_texts = [preprocess_text(text) for text in ANTI_PROTOTYPES]
    return radical_texts, radical_labels, anti_texts


def compute_semantic_scores(
    clean_texts: List[str],
    embedding_model,
    tfidf_vectorizer: TfidfVectorizer,
    X_tfidf,
):
    radical_texts, radical_labels, anti_texts = build_prototype_lists()

    if embedding_model is not None:
        item_matrix = embedding_model.encode(
            clean_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        radical_proto_matrix = embedding_model.encode(
            radical_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        anti_proto_matrix = embedding_model.encode(
            anti_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        source = "MiniLM embeddings"
    else:
        item_matrix = X_tfidf
        radical_proto_matrix = tfidf_vectorizer.transform(radical_texts)
        anti_proto_matrix = tfidf_vectorizer.transform(anti_texts)
        source = "TF-IDF semantic fallback"

    radical_sim = cosine_similarity(item_matrix, radical_proto_matrix)
    anti_sim = cosine_similarity(item_matrix, anti_proto_matrix)

    best_radical = radical_sim.max(axis=1)
    best_anti = anti_sim.max(axis=1)
    best_idx = radical_sim.argmax(axis=1)

    best_labels = [radical_labels[int(i)] for i in best_idx]
    semantic_scores = []
    anti_scores = []
    radical_similarity_scores = []
    semantic_margins = []
    for rad_sim, anti_sim_value in zip(best_radical, best_anti):
        rad = float(rad_sim)
        anti = float(anti_sim_value)
        margin = max(rad - anti, 0.0)
        score = clamp((((0.72 * rad) + (0.28 * margin)) - 0.16) / 0.42 * 100.0)
        if anti > rad and rad < 0.45:
            score = min(score, 35.0)
        semantic_scores.append(score)
        anti_scores.append(clamp(anti * 100.0))
        radical_similarity_scores.append(clamp(rad * 100.0))
        semantic_margins.append(clamp(margin * 100.0))

    return {
        "semantic_score": semantic_scores,
        "semantic_similarity": radical_similarity_scores,
        "semantic_anti_score": anti_scores,
        "semantic_margin": semantic_margins,
        "semantic_label": best_labels,
        "semantic_source": source,
        "feature_matrix": item_matrix,
    }


# ============================================================
# SNA HELPERS
# ============================================================
def get_user_keyword_map(df_source: pd.DataFrame, tfidf_vectorizer: TfidfVectorizer, top_n: int = 8, id_col: str = "entity_id") -> Dict[str, List[str]]:
    grouped = df_source.groupby(id_col)["clean_text"].apply(lambda x: " ".join(x.tolist()))
    if grouped.empty:
        return {}
    X_user = tfidf_vectorizer.transform(grouped.tolist())
    terms = np.array(tfidf_vectorizer.get_feature_names_out())
    keyword_map = {}
    for uid, row in zip(grouped.index.tolist(), X_user):
        arr = row.toarray().ravel()
        if np.count_nonzero(arr) == 0:
            keyword_map[uid] = []
            continue
        top_idx = np.argsort(arr)[::-1][:top_n]
        keyword_map[uid] = [terms[i] for i in top_idx if arr[i] > 0]
    return keyword_map


def build_account_narrative_profiles(df_source: pd.DataFrame, id_col: str = "entity_id", name_col: str = "entity_name", label_col: str = "entity_label") -> Dict[str, Dict[str, object]]:
    profiles: Dict[str, Dict[str, object]] = {}
    if df_source.empty:
        return profiles
    for uid, group in df_source.groupby(id_col):
        semantic_counts = Counter(group["semantic_label"].fillna("Tidak terdefinisi"))
        dominant_narrative, dominant_count = semantic_counts.most_common(1)[0]
        narrative_mix = " | ".join(f"{label}:{count}" for label, count in semantic_counts.most_common(4))
        profiles[str(uid)] = {
            "dominant_narrative": dominant_narrative,
            "narrative_mix": narrative_mix,
            "narrative_diversity": len(semantic_counts),
            "cluster_id": SEMANTIC_GROUP_TO_CLUSTER.get(dominant_narrative, 0),
            "dominant_share": round(dominant_count / max(len(group), 1), 2),
            "entity_name": Counter(group[name_col].astype(str)).most_common(1)[0][0] if name_col in group.columns else str(uid),
            "entity_label": Counter(group[label_col].astype(str)).most_common(1)[0][0] if label_col in group.columns else str(uid),
            "source_uid_count": int(group["user_id"].nunique()),
            "source_uid_list": ", ".join(sorted(set(group["user_id"].astype(str)))[:8]),
        }
    return profiles


def build_similarity_graph(
    feature_matrix,
    df_posts: pd.DataFrame,
    threshold: float,
    total_posts_map: Dict[str, int],
    radical_posts_map: Dict[str, int],
    user_keyword_map: Dict[str, List[str]],
    account_profile_map: Dict[str, Dict[str, object]],
    id_col: str = "entity_id",
    name_col: str = "entity_name",
    label_col: str = "entity_label",
):
    df_posts = df_posts.reset_index(drop=True)
    sim = cosine_similarity(feature_matrix)
    G = nx.Graph()

    # Fallback agar fungsi tetap kompatibel dengan dataset lama.
    if id_col not in df_posts.columns:
        id_col = "user_id"
    if name_col not in df_posts.columns:
        name_col = "nama" if "nama" in df_posts.columns else id_col
    if label_col not in df_posts.columns:
        label_col = name_col

    unique_entities = df_posts[[id_col, name_col, label_col]].drop_duplicates(subset=[id_col]).set_index(id_col)
    for entity_id, row in unique_entities.iterrows():
        profile = account_profile_map.get(str(entity_id), {})
        label_value = row[label_col] if pd.notna(row[label_col]) and str(row[label_col]).strip() else row[name_col]
        display_name = row[name_col] if pd.notna(row[name_col]) and str(row[name_col]).strip() else str(entity_id)
        G.add_node(
            entity_id,
            name=display_name,
            label=str(label_value),
            short_label=shorten(str(label_value), width=28, placeholder="..."),
            total_posts=int(total_posts_map.get(entity_id, 0)),
            rad_posts=int(radical_posts_map.get(entity_id, 0)),
            dominant_narrative=profile.get("dominant_narrative", "Tidak terdefinisi"),
            narrative_mix=profile.get("narrative_mix", "-"),
            narrative_diversity=int(profile.get("narrative_diversity", 0)),
            cluster_id=int(profile.get("cluster_id", 0)),
            source_uid_count=int(profile.get("source_uid_count", 1)),
            source_uid_list=profile.get("source_uid_list", str(entity_id)),
            entity_name=profile.get("entity_name", display_name),
            entity_label=profile.get("entity_label", str(label_value)),
        )

    posts_by_entity = df_posts.groupby(id_col).apply(lambda x: x.index.tolist()).to_dict()
    entity_ids = list(posts_by_entity.keys())
    narrative_by_entity = df_posts.groupby(id_col)["semantic_label"].apply(lambda x: sorted(set(x.astype(str).tolist()))).to_dict()

    for i in range(len(entity_ids)):
        for j in range(i + 1, len(entity_ids)):
            u = entity_ids[i]
            v = entity_ids[j]
            idx_u = posts_by_entity[u]
            idx_v = posts_by_entity[v]
            if not idx_u or not idx_v:
                continue

            pair_sims = sim[np.ix_(idx_u, idx_v)]
            max_sim = float(pair_sims.max())
            qualifying = pair_sims[pair_sims >= threshold]
            if max_sim >= threshold:
                pair_count = int(qualifying.size)
                mean_sim = float(qualifying.mean()) if pair_count > 0 else max_sim
                if max_sim >= 0.78:
                    relation = "Sangat Kuat"
                elif max_sim >= 0.63:
                    relation = "Kuat"
                elif max_sim >= 0.50:
                    relation = "Sedang"
                else:
                    relation = "Lemah"

                shared = sorted(set(user_keyword_map.get(u, [])) & set(user_keyword_map.get(v, [])))
                if not shared:
                    shared = (user_keyword_map.get(u, [])[:2] + user_keyword_map.get(v, [])[:2])[:4]
                shared_text = ", ".join(shared[:4]) if shared else "Tidak dominan"
                shared_narratives = sorted(set(narrative_by_entity.get(u, [])) & set(narrative_by_entity.get(v, [])))
                shared_narratives_text = ", ".join(shared_narratives[:3]) if shared_narratives else "Beragam"

                G.add_edge(
                    u,
                    v,
                    weight=max_sim,
                    mean_weight=mean_sim,
                    pair_count=pair_count,
                    relation=relation,
                    shared_terms=shared_text,
                    shared_narratives=shared_narratives_text,
                )
    return G


def prune_graph_for_visualization(G: nx.Graph, max_edges_per_node: int = 3, min_pair_count: int = 1) -> nx.Graph:
    if G.number_of_edges() == 0:
        return G.copy()
    H = nx.Graph()
    for n, data in G.nodes(data=True):
        H.add_node(n, **data)

    selected = set()
    degree_budget = defaultdict(int)
    ranked_edges = sorted(
        G.edges(data=True),
        key=lambda item: (float(item[2].get("weight", 0)), float(item[2].get("mean_weight", 0)), int(item[2].get("pair_count", 0))),
        reverse=True,
    )
    for u, v, data in ranked_edges:
        if int(data.get("pair_count", 0)) < min_pair_count:
            continue
        if degree_budget[u] >= max_edges_per_node or degree_budget[v] >= max_edges_per_node:
            continue
        key = tuple(sorted((u, v)))
        if key in selected:
            continue
        selected.add(key)
        degree_budget[u] += 1
        degree_budget[v] += 1

    for node in G.nodes():
        if degree_budget[node] > 0:
            continue
        incident = sorted(G.edges(node, data=True), key=lambda item: (float(item[2].get("weight", 0)), int(item[2].get("pair_count", 0))), reverse=True)
        if incident:
            u, v, _ = incident[0]
            selected.add(tuple(sorted((u, v))))

    for u, v, data in G.edges(data=True):
        if tuple(sorted((u, v))) in selected:
            H.add_edge(u, v, **data)

    isolates = list(nx.isolates(H))
    if isolates and len(isolates) < H.number_of_nodes():
        H.remove_nodes_from(isolates)
    return H


def cluster_accounts_by_narrative(feature_matrix, df_posts: pd.DataFrame, n_clusters: int = 3):
    user_ids = df_posts["user_id"].unique().tolist()
    return {uid: 0 for uid in user_ids}


# ============================================================
# ANALYSIS HELPERS
# ============================================================
def build_detection_reason(row: pd.Series) -> str:
    reasons = []
    if row.get("lexicon_hit_count", 0) > 0:
        reasons.append(f"lexicon {int(row['lexicon_hit_count'])} istilah")
    if row.get("strong_hit_count", 0) > 0:
        reasons.append(f"indikator kuat {int(row['strong_hit_count'])}")
    if row.get("call_hit_count", 0) > 0:
        reasons.append("pola ajakan")
    if row.get("praise_hit_count", 0) > 0:
        reasons.append("glorifikasi")
    if row.get("semantic_label"):
        reasons.append(f"mirip narasi {str(row['semantic_label']).lower()}")
    if row.get("anti_hit_count", 0) > 0:
        reasons.append("konteks kontra menurunkan skor")
    if row.get("reporting_hit_count", 0) > 0:
        reasons.append("konteks berita menurunkan skor")
    if row.get("quote_hit_count", 0) > 0:
        reasons.append("indikasi kutipan")
    if row.get("negation_hit_count", 0) > 0:
        reasons.append("indikasi penolakan")
    if row.get("anomali_flag") == "Anomali":
        reasons.append("engagement anomali")
    return "; ".join(reasons) if reasons else "belum ada alasan dominan"


def generate_recommendation_for_post(row: pd.Series) -> str:
    risk_level = row.get("risk_level", "Rendah")
    category = row.get("semantic_label", "Narasi Umum")
    anomaly = row.get("anomali_flag", "Normal")

    if risk_level == "Kritis":
        action = "Eskalasi untuk review manual segera, preservasi evidensi, dan pemetaan akun terhubung."
    elif risk_level == "Tinggi":
        action = "Masuk shortlist investigasi, validasi konteks, dan pantau akun/relasi narasi terkait."
    elif risk_level == "Sedang":
        action = "Masukkan watchlist tematik dan evaluasi ulang bila engagement meningkat."
    else:
        action = "Arsipkan sebagai sinyal rendah dan lakukan sampling review berkala."

    if category == "Ajakan Kekerasan":
        action += " Prioritaskan verifikasi unsur ajakan kekerasan dan target permusuhan."
    elif category == "Rekrutmen / Baiat":
        action += " Fokus pada pola rekrutmen, migrasi kanal, dan ajakan bergabung."
    elif category == "Glorifikasi Martir":
        action += " Siapkan kontra-narasi yang menolak glorifikasi kekerasan dan syahid palsu."
    elif category == "Doktrin Takfiri":
        action += " Libatkan kontra-narasi teologis untuk meluruskan doktrin takfiri."
    elif category == "Delegitimasi Sistem Negara":
        action += " Validasi unsur delegitimasi terhadap negara, demokrasi, atau pemerintah sah, lalu pisahkan kritik biasa dari propaganda anti-sistem."
    elif category == "Doktrinasi Khilafah":
        action += " Cermati pola solusi tunggal khilafah, penguatan identitas ideologis, dan potensi migrasi ke narasi rekrutmen."
    elif category == "Intoleransi Identitas":
        action += " Cek sasaran intoleransi, potensi ujaran kebencian, dan kebutuhan kontra-narasi toleransi yang proporsional."
    elif category == "Anti Moderasi / Ulama":
        action += " Telaah serangan pada ulama/tokoh moderat dan siapkan rujukan klarifikasi keagamaan yang kredibel."
    elif category == "Importasi Konflik Global":
        action += " Pantau apakah isu luar negeri digunakan untuk mobilisasi emosi, rekrutmen, atau eskalasi ke ajakan aksi."
    elif category == "Demolisi / Pembangkangan":
        action += " Prioritaskan review manual karena narasi mulai mengarah pada pembangkangan, pemisahan diri, atau justifikasi kekacauan sosial."

    if anomaly == "Anomali":
        action += " Karena engagement anomali, cek amplifikasi, repost, dan potensi penyebaran cepat."

    return action



def build_strategic_recommendations(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame) -> List[str]:
    recommendations = []
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    recruit = int((df_all["semantic_label"] == "Rekrutmen / Baiat").sum())
    violence = int((df_all["semantic_label"] == "Ajakan Kekerasan").sum())
    anomaly_priority = int(((df_all["anomali_flag"] == "Anomali") & (df_all["priority_score"] >= 75)).sum())

    if kritis > 0:
        recommendations.append(
            f"Terdapat {kritis} posting berisiko kritis. Bentuk antrean review prioritas 24 jam dan pisahkan evidensi per akun serta per narasi dominan."
        )
    if recruit > 0:
        recommendations.append(
            f"Narasi rekrutmen/baiat muncul pada {recruit} posting. Fokus strategis: identifikasi pola ajakan bergabung, migrasi kanal, dan hubungan antar akun perekrut."
        )
    if violence > 0:
        recommendations.append(
            f"Narasi ajakan kekerasan muncul pada {violence} posting. Siapkan klasifikasi manual yang menilai target serangan, kata kerja ajakan, dan legitimasi kekerasan."
        )
    if anomaly_priority > 0:
        recommendations.append(
            f"Ada {anomaly_priority} konten prioritas dengan engagement anomali. Lakukan analisis amplifikasi, cek akun pendorong, dan pantau lonjakan distribusi."
        )

    if not account_summary.empty:
        top_account = account_summary.iloc[0]
        recommendations.append(
            f"Akun dengan rata-rata risiko tertinggi saat ini adalah {top_account['nama']} ({top_account['user_id']}). Gunakan sebagai titik awal pemetaan relasi, arsip konten, dan analisis kronologi."
        )
        if "narrative_diversity" in account_summary.columns:
            multi_accounts = int((account_summary["narrative_diversity"] >= 2).sum())
            if multi_accounts > 0:
                recommendations.append(
                    f"Terdapat {multi_accounts} akun yang membawa lebih dari satu narasi dominan. Lakukan telaah lintas-post per akun agar pergeseran dari doktrin, rekrutmen, hingga ajakan kekerasan tidak terlewat."
                )

    if not edge_rows.empty:
        top_edge = edge_rows.iloc[0]
        recommendations.append(
            f"Hubungan jaringan terkuat berada antara {top_edge['akun_1']} dan {top_edge['akun_2']} dengan similarity {top_edge['similarity']:.2f}. Gunakan relasi ini untuk membaca potensi kesamaan narasi dan peran akun sebagai hub."
        )

    recommendations.append(
        "Secara strategis, hasil sistem sebaiknya dipakai sebagai alat triase risiko: skor hybrid untuk prioritisasi, SNA untuk konteks hubungan, dan review manual untuk keputusan akhir agar false positive tetap terkendali."
    )
    return recommendations





def chunk_dataframe(df_source: pd.DataFrame, chunk_size: int) -> List[pd.DataFrame]:
    if df_source is None or df_source.empty:
        return []
    return [df_source.iloc[i:i + chunk_size].copy() for i in range(0, len(df_source), chunk_size)]


def build_report_sections(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame):
    priority_full = df_all.sort_values(["priority_score", "final_risk_score"], ascending=False).copy()
    account_full = account_summary.sort_values(["avg_risk", "priority_posts", "high_risk_posts"], ascending=False).copy()
    edge_full = edge_rows.sort_values(["similarity", "pair_count"], ascending=False).copy()
    return priority_full, account_full, edge_full


def add_table_style(table_obj, header_color, body_color):
    table_obj.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 1), (-1, -1), body_color),
    ]))
    return table_obj


def append_reportlab_paginated_table(story, styles, title: str, table_header: List[str], table_rows: List[List], col_widths, header_color, body_color, rows_per_page: int = 25):
    if not table_rows:
        return
    total_chunks = (len(table_rows) + rows_per_page - 1) // rows_per_page
    for idx, start in enumerate(range(0, len(table_rows), rows_per_page), start=1):
        chunk = table_rows[start:start + rows_per_page]
        suffix = f" (lanjutan {idx}/{total_chunks})" if total_chunks > 1 else ""
        story.append(Paragraph(f"{title}{suffix}", styles["SectionTitleCustom"]))
        table = Table([table_header] + chunk, colWidths=col_widths, repeatRows=1)
        add_table_style(table, header_color, body_color)
        story.append(table)
        story.append(Spacer(1, 0.25 * cm))
        if idx < total_chunks:
            story.append(PageBreak())


def _build_simple_pdf_page(pdf: PdfPages, title: str, lines: List[str]):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(0.06, 0.965, title, fontsize=17, fontweight="bold", ha="left", va="top", color="#111827")
    y = 0.93
    for line in lines:
        wrapped = wrap(str(line), width=95) if line else [""]
        for sub in wrapped:
            if y < 0.06:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("white")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")
                fig.text(0.06, 0.965, title + " (lanjutan)", fontsize=17, fontweight="bold", ha="left", va="top", color="#111827")
                y = 0.93
            fig.text(0.06, y, sub, fontsize=10.2, ha="left", va="top", color="#1f2937")
            y -= 0.022
        y -= 0.008
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def create_basic_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
) -> bytes:
    buffer = io.BytesIO()
    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)

    with PdfPages(buffer) as pdf:
        total_posts = len(df_all)
        total_users = df_all["user_id"].nunique()
        kritis = int((df_all["risk_level"] == "Kritis").sum())
        tinggi = int((df_all["risk_level"] == "Tinggi").sum())
        prioritas = int((df_all["priority_score"] >= 75).sum())

        lines_page1 = [
            f"Dataset: {dataset_name}",
            f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            "",
            "Ringkasan Eksekutif",
            f"- Total posting: {total_posts:,}",
            f"- Akun unik: {total_users:,}",
            f"- Risiko kritis: {kritis:,}",
            f"- Risiko tinggi: {tinggi:,}",
            f"- Prioritas investigasi: {prioritas:,}",
            f"- Total akun pada lampiran: {len(account_full):,}",
            f"- Total relasi jaringan pada lampiran: {len(edge_full):,}",
            "",
            "Temuan Strategis",
        ]
        lines_page1.extend([f"- {rec}" for rec in strategic_recommendations[:8]])
        _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines_page1)

        if priority_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Konten Prioritas", "- Tidak ada konten prioritas pada dataset ini."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(priority_full, 6), start=1):
                lines = [f"Lampiran A - Konten Prioritas (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 6):
                    lines.extend([
                        f"{i}. Akun: {row['nama']} ({row['user_id']})",
                        f"   Risk: {row['final_risk_score']:.1f}% | Priority: {row['priority_score']:.1f}% | Level: {row['risk_level']}",
                        f"   Deteksi: {shorten(str(row['alasan_deteksi']), width=175, placeholder='...')}",
                        f"   Tindak lanjut: {shorten(str(row['saran_tindak_lanjut']), width=175, placeholder='...')}",
                        "",
                    ])
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

        if account_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Lampiran B - Ringkasan Akun", "- Tidak ada ringkasan akun berisiko."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(account_full, 12), start=1):
                lines = [f"Lampiran B - Ringkasan Akun (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 12):
                    lines.append(
                        f"{i}. {row['nama']} ({row['user_id']}) | total_post={int(row['total_posts'])} | post_risiko={int(row['high_risk_posts'])} | avg_risk={row['avg_risk']:.1f}% | priority_post={int(row['priority_posts'])}"
                    )
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

        if edge_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Lampiran C - Jaringan Narasi", "- Belum ada edge yang terbentuk pada threshold saat ini."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(edge_full, 10), start=1):
                lines = [f"Lampiran C - Jaringan Narasi (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 10):
                    lines.append(
                        f"{i}. {row['akun_1']} ↔ {row['akun_2']} | similarity={row['similarity']:.2f} | relasi={row['relation']} | pair_count={row['pair_count']} | shared_terms={shorten(str(row['shared_terms']), width=80, placeholder='...')}"
                    )
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

    buffer.seek(0)
    return buffer.getvalue()


def create_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
) -> bytes:
    if not HAS_REPORTLAB:
        return create_basic_pdf_report(
            dataset_name=dataset_name,
            df_all=df_all,
            account_summary=account_summary,
            edge_rows=edge_rows,
            strategic_recommendations=strategic_recommendations,
        )

    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.3 * cm,
        rightMargin=1.3 * cm,
        topMargin=1.1 * cm,
        bottomMargin=1.1 * cm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall", fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name="SectionTitleCustom", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a")))

    story = []
    story.append(Paragraph("Laporan Analisis Risiko Konten Radikal", styles["Title"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(f"Dataset: {dataset_name}", styles["BodyText"]))
    story.append(Paragraph(f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}", styles["BodyText"]))
    story.append(Spacer(1, 0.35 * cm))

    total_posts = len(df_all)
    total_users = df_all["user_id"].nunique()
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    prioritas = int((df_all["priority_score"] >= 75).sum())

    summary_data = [
        ["Metrik", "Nilai"],
        ["Total posting", f"{total_posts:,}"],
        ["Akun unik", f"{total_users:,}"],
        ["Risiko kritis", f"{kritis:,}"],
        ["Risiko tinggi", f"{tinggi:,}"],
        ["Prioritas investigasi", f"{prioritas:,}"],
        ["Lampiran konten prioritas", f"{len(priority_full):,}"],
        ["Lampiran akun", f"{len(account_full):,}"],
        ["Lampiran relasi jaringan", f"{len(edge_full):,}"],
    ]
    summary_table = Table(summary_data, colWidths=[7 * cm, 5 * cm])
    add_table_style(summary_table, colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"))
    story.append(Paragraph("Ringkasan Eksekutif", styles["SectionTitleCustom"]))
    story.append(summary_table)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Temuan Strategis", styles["SectionTitleCustom"]))
    for rec in strategic_recommendations[:8]:
        story.append(Paragraph(f"• {rec}", styles["BodySmall"]))
        story.append(Spacer(1, 0.06 * cm))
    story.append(Spacer(1, 0.18 * cm))

    priority_rows = []
    for _, row in priority_full.iterrows():
        priority_rows.append([
            shorten(str(row["nama"]), width=18, placeholder="..."),
            f"{row['final_risk_score']:.1f}",
            f"{row['priority_score']:.1f}",
            str(row["risk_level"]),
            shorten(str(row["alasan_deteksi"]), width=46, placeholder="..."),
            shorten(str(row["saran_tindak_lanjut"]), width=44, placeholder="..."),
        ])
    append_reportlab_paginated_table(
        story, styles, "Lampiran A - Konten Prioritas Lengkap",
        ["Akun", "Risk %", "Priority %", "Level", "Indikator Sistem", "Tindak Lanjut"],
        priority_rows,
        [2.6 * cm, 1.7 * cm, 2.0 * cm, 1.8 * cm, 4.8 * cm, 4.8 * cm],
        colors.HexColor("#7f1d1d"), colors.HexColor("#fff7f7"), rows_per_page=18
    )

    account_rows = []
    for _, row in account_full.iterrows():
        account_rows.append([
            shorten(str(row["nama"]), width=20, placeholder="..."),
            str(row["user_id"]),
            int(row["total_posts"]),
            int(row["high_risk_posts"]),
            f"{row['avg_risk']:.1f}",
            int(row["priority_posts"]),
            shorten(str(row.get("dominant_narrative", "-")), width=18, placeholder="..."),
        ])
    if priority_rows and account_rows:
        story.append(PageBreak())
    append_reportlab_paginated_table(
        story, styles, "Lampiran B - Ringkasan Akun Lengkap",
        ["Akun", "UID", "Post Total", "Post Risiko", "Avg Risk", "Priority", "Narasi Dominan"],
        account_rows,
        [2.7 * cm, 2.2 * cm, 1.7 * cm, 1.9 * cm, 1.8 * cm, 1.6 * cm, 4.4 * cm],
        colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"), rows_per_page=20
    )

    edge_rows_data = []
    for _, row in edge_full.iterrows():
        edge_rows_data.append([
            shorten(str(row["akun_1"]), width=16, placeholder="..."),
            shorten(str(row["akun_2"]), width=16, placeholder="..."),
            f"{row['similarity']:.2f}",
            str(row["relation"]),
            int(row.get("pair_count", 0)),
            shorten(str(row.get("shared_terms", "-")), width=26, placeholder="..."),
        ])
    if (priority_rows or account_rows) and edge_rows_data:
        story.append(PageBreak())
    append_reportlab_paginated_table(
        story, styles, "Lampiran C - Relasi Jaringan Lengkap",
        ["Akun 1", "Akun 2", "Similarity", "Relasi", "Pairs", "Shared Terms"],
        edge_rows_data,
        [3.0 * cm, 3.0 * cm, 1.8 * cm, 2.2 * cm, 1.4 * cm, 5.2 * cm],
        colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"), rows_per_page=22
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def _pdf_render_text_page(pdf: PdfPages, title: str, subtitle: str | None = None, bullets: List[str] | None = None):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(0.06, 0.965, title, fontsize=20, fontweight="bold", ha="left", va="top", color="#0f172a")
    y = 0.92
    if subtitle:
        for line in wrap(str(subtitle), width=95):
            fig.text(0.06, y, line, fontsize=10.8, ha="left", va="top", color="#334155")
            y -= 0.022
        y -= 0.012

    for bullet in bullets or []:
        wrapped = wrap(str(bullet), width=96)
        if not wrapped:
            y -= 0.015
            continue
        fig.text(0.07, y, f"• {wrapped[0]}", fontsize=10.5, ha="left", va="top", color="#111827")
        y -= 0.022
        for sub in wrapped[1:]:
            fig.text(0.092, y, sub, fontsize=10.2, ha="left", va="top", color="#1f2937")
            y -= 0.020
        y -= 0.006
        if y < 0.08:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            fig.text(0.06, 0.965, title + " (lanjutan)", fontsize=20, fontweight="bold", ha="left", va="top", color="#0f172a")
            y = 0.92
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_save_fig(pdf: PdfPages, fig):
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_make_wordcloud_figure(series: pd.Series, title: str):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111)
    txt = " ".join(series.dropna().astype(str).tolist())
    if not txt.strip():
        ax.axis("off")
        ax.text(0.5, 0.5, "Tidak ada teks yang dapat divisualisasikan.", ha="center", va="center", fontsize=14, color="#334155")
        ax.set_title(title, fontsize=18, fontweight="bold", color="#0f172a")
        return fig

    wc = WordCloud(
        width=1400,
        height=800,
        background_color="white",
        stopwords=STOPWORDS_WORDCLOUD,
        collocations=False,
    ).generate(txt)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", color="#0f172a")
    return fig


def _pdf_add_dataframe_table_pages(
    pdf: PdfPages,
    df_source: pd.DataFrame,
    title: str,
    column_map: Dict[str, str],
    rows_per_page: int = 18,
    landscape: bool = True,
    width_map: Dict[str, int] | None = None,
):
    if df_source is None or df_source.empty:
        _pdf_render_text_page(pdf, title, bullets=["Tidak ada data untuk bagian ini."])
        return

    disp = df_source[list(column_map.keys())].copy().rename(columns=column_map)
    width_map = width_map or {}
    for col in disp.columns:
        max_w = width_map.get(col, 26)
        disp[col] = disp[col].apply(lambda x: shorten(str(x), width=max_w, placeholder="..."))

    total_pages = (len(disp) + rows_per_page - 1) // rows_per_page
    for idx, start in enumerate(range(0, len(disp), rows_per_page), start=1):
        chunk = disp.iloc[start:start + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27) if landscape else (8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_title(f"{title} ({idx}/{total_pages})", fontsize=18, fontweight="bold", color="#0f172a", loc="left", pad=14)
        table = ax.table(
            cellText=chunk.values,
            colLabels=chunk.columns,
            cellLoc="left",
            colLoc="left",
            loc="upper center",
            bbox=[0.0, 0.01, 1.0, 0.93],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.7)
        table.scale(1, 1.35)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            if r == 0:
                cell.set_facecolor("#0f172a")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("#f8fafc")
                cell.get_text().set_color("#111827")
        _pdf_save_fig(pdf, fig)


def create_visual_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
    G: nx.Graph | None,
    account_clusters: Dict[str, int],
    cluster_info: Dict[int, Dict[str, str]],
    risk_threshold: float,
    priority_threshold: float,
    sim_threshold: float,
    node_size_base: int,
    include_appendices: bool = True,
) -> bytes:
    buffer = io.BytesIO()
    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)

    total_posts = len(df_all)
    total_users = df_all["user_id"].nunique()
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    prioritas = int((df_all["priority_score"] >= priority_threshold).sum())
    n_anomali = int((df_all["anomali_flag"] == "Anomali").sum())

    with PdfPages(buffer) as pdf:
        info = pdf.infodict()
        info["Title"] = "Laporan Analisis Risiko Konten Radikal"
        info["Author"] = "ChatGPT"
        info["Subject"] = "Laporan visual lengkap dari dashboard analisis risiko konten radikal"

        # Cover / executive summary
        summary_bullets = [
            f"Dataset: {dataset_name}",
            f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            f"Total posting: {total_posts:,} | Akun unik: {total_users:,} | Post anomali: {n_anomali:,}",
            f"Risiko kritis: {kritis:,} | Risiko tinggi: {tinggi:,} | Prioritas investigasi: {prioritas:,}",
            f"Threshold risiko final: {risk_threshold:.0f}% | Threshold prioritas: {priority_threshold:.0f}% | Threshold similarity SNA: {sim_threshold:.2f}",
            "Laporan ini menyatukan isi dashboard ke dalam bentuk dokumen: ringkasan, grafik analitik, wordcloud, distribusi skor hybrid, jaringan narasi, dan lampiran tabel lengkap.",
        ]
        summary_bullets.extend(str(x) for x in strategic_recommendations[:8])
        _pdf_render_text_page(
            pdf,
            "Laporan Analisis Risiko Konten Radikal",
            subtitle="Dokumen ini dirancang sebagai versi laporan dari dashboard sehingga pengguna dapat langsung mengunduh hasil analisis lengkap beserta visual utamanya.",
            bullets=summary_bullets,
        )

        # Dashboard visuals page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Ringkasan Dashboard", fontsize=20, fontweight="bold", color="#0f172a")

        comp_means = pd.Series({
            "Rule": df_all["rule_score"].mean(),
            "IndoBERT": df_all["indobert_score"].mean(),
            "Semantic": df_all["semantic_score"].mean(),
            "Final": df_all["final_risk_score"].mean(),
        })
        axes[0, 0].bar(comp_means.index, comp_means.values, color=["#ef4444", "#3b82f6", "#f59e0b", "#7c3aed"])
        axes[0, 0].set_title("Rata-rata Komponen Risiko")
        axes[0, 0].set_ylim(0, 100)
        axes[0, 0].grid(axis="y", alpha=0.2)

        risk_counts = df_all["risk_level"].value_counts()
        if not risk_counts.empty:
            colors_r = ["#991b1b", "#dc2626", "#f59e0b", "#22c55e"][:len(risk_counts)]
            axes[0, 1].pie(risk_counts.values, labels=risk_counts.index, autopct="%1.1f%%", colors=colors_r, startangle=90)
        axes[0, 1].set_title("Distribusi Level Risiko")

        top_accounts = account_full.head(10).sort_values("avg_risk")
        if not top_accounts.empty:
            axes[1, 0].barh(top_accounts["nama"], top_accounts["avg_risk"], color="#ef4444")
            axes[1, 0].set_title("Top Akun Berdasarkan Avg Risk")
            axes[1, 0].set_xlabel("Avg Risk Score")
        else:
            axes[1, 0].text(0.5, 0.5, "Tidak ada data akun", ha="center", va="center")
            axes[1, 0].set_title("Top Akun Berdasarkan Avg Risk")

        cat_counts = df_all["dominant_rule_category"].fillna("Tidak ada").value_counts().head(8)
        axes[1, 1].bar(cat_counts.index, cat_counts.values, color="#3b82f6")
        axes[1, 1].set_title("Kategori Lexicon Dominan")
        axes[1, 1].tick_params(axis="x", rotation=30)
        axes[1, 1].grid(axis="y", alpha=0.2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # Narrative and context page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Analisis Narasi dan False Positive Control", fontsize=20, fontweight="bold", color="#0f172a")

        context_counts = pd.Series({
            "Kontra/Edukatif": int((df_all["anti_hit_count"] > 0).sum()),
            "Pemberitaan": int((df_all["reporting_hit_count"] > 0).sum()),
            "Tanpa Context": int(((df_all["anti_hit_count"] == 0) & (df_all["reporting_hit_count"] == 0)).sum()),
        })
        axes[0, 0].pie(context_counts.values, labels=context_counts.index, autopct="%1.1f%%", colors=["#22c55e", "#38bdf8", "#94a3b8"], startangle=90)
        axes[0, 0].set_title("Konteks yang Menekan False Positive")

        semantic_counts = df_all["semantic_label"].fillna("Tidak terdefinisi").value_counts().head(8)
        axes[0, 1].bar(semantic_counts.index, semantic_counts.values, color="#f59e0b")
        axes[0, 1].set_title("Narasi Semantik Dominan")
        axes[0, 1].tick_params(axis="x", rotation=30)
        axes[0, 1].grid(axis="y", alpha=0.2)

        sent_counts = df_all["llm_sentiment_label"].fillna("none").value_counts()
        axes[1, 0].bar(sent_counts.index, sent_counts.values, color=["#ef4444", "#38bdf8", "#22c55e", "#94a3b8"][:len(sent_counts)])
        axes[1, 0].set_title("Distribusi Label IndoBERT")
        axes[1, 0].grid(axis="y", alpha=0.2)

        prio_counts = df_all["priority_level"].fillna("-").value_counts()
        axes[1, 1].bar(prio_counts.index, prio_counts.values, color="#7c3aed")
        axes[1, 1].set_title("Distribusi Priority Level")
        axes[1, 1].grid(axis="y", alpha=0.2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # Wordcloud pages
        _pdf_save_fig(pdf, _pdf_make_wordcloud_figure(df_all["clean_text"], "WordCloud - Seluruh Postingan"))
        high_risk_subset = df_all[df_all["final_risk_score"] >= risk_threshold]
        _pdf_save_fig(pdf, _pdf_make_wordcloud_figure(high_risk_subset["clean_text"], "WordCloud - Postingan Risiko Tinggi"))

        # Priority and hybrid analysis page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Prioritas Risiko dan Skor Hybrid", fontsize=20, fontweight="bold", color="#0f172a")

        scatter = axes[0, 0].scatter(
            df_all["total_engagement"],
            df_all["final_risk_score"],
            c=df_all["priority_score"],
            cmap="Reds",
            alpha=0.75,
            s=28,
        )
        axes[0, 0].set_title("Risk Score vs Engagement")
        axes[0, 0].set_xlabel("Total Engagement")
        axes[0, 0].set_ylabel("Final Risk Score (%)")
        fig.colorbar(scatter, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Priority Score")

        axes[0, 1].hist(df_all["priority_score"], bins=20, color="#7c3aed", alpha=0.85)
        axes[0, 1].axvline(priority_threshold, color="#ef4444", linestyle="--", linewidth=1.5)
        axes[0, 1].set_title("Distribusi Priority Score")
        axes[0, 1].set_xlabel("Priority Score (%)")
        axes[0, 1].set_ylabel("Jumlah Postingan")

        box_data = [df_all["rule_score"], df_all["indobert_score"], df_all["semantic_score"], df_all["final_risk_score"]]
        axes[1, 0].boxplot(box_data, labels=["Rule", "IndoBERT", "Semantic", "Final"], patch_artist=True)
        axes[1, 0].set_title("Sebaran Empat Komponen Skor")
        axes[1, 0].set_ylim(0, 100)
        axes[1, 0].grid(axis="y", alpha=0.2)

        relation_counts = edge_full["relation"].value_counts() if not edge_full.empty else pd.Series(dtype=int)
        if not relation_counts.empty:
            axes[1, 1].bar(relation_counts.index, relation_counts.values, color="#38bdf8")
            axes[1, 1].set_title("Distribusi Kekuatan Relasi Edge")
            axes[1, 1].grid(axis="y", alpha=0.2)
        else:
            axes[1, 1].axis("off")
            axes[1, 1].text(0.5, 0.5, "Belum ada edge pada threshold saat ini.", ha="center", va="center", fontsize=12, color="#334155")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # SNA page
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111)
        ax.set_title("Peta Jaringan Narasi (SNA)", fontsize=20, fontweight="bold", color="#0f172a")
        ax.axis("off")
        if G is None or G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Belum cukup data untuk membentuk jaringan narasi pada threshold saat ini.", ha="center", va="center", fontsize=13, color="#334155")
        else:
            pos = nx.spring_layout(G, seed=42, k=0.65)
            edge_weights = [0.8 + 2.2 * float(G[u][v].get("weight", 0)) for u, v in G.edges()]
            nx.draw_networkx_edges(G, pos, ax=ax, width=edge_weights, edge_color="#94a3b8", alpha=0.7)

            for cid, info_map in cluster_info.items():
                nodes = [n for n in G.nodes() if int(G.nodes[n].get("cluster_id", account_clusters.get(n, 0))) == cid]
                if not nodes:
                    continue
                sizes = [node_size_base + np.sqrt(max(G.nodes[n].get("total_posts", 1), 1)) * 45 for n in nodes]
                nx.draw_networkx_nodes(
                    G,
                    pos,
                    nodelist=nodes,
                    node_color=info_map["color"],
                    node_size=sizes,
                    alpha=0.9,
                    linewidths=1,
                    edgecolors="#111827",
                    ax=ax,
                    label=info_map["label"],
                )
            top_label_nodes = [uid for uid, _ in sorted(G.degree, key=lambda x: x[1], reverse=True)[:15]]
            labels = {uid: G.nodes[uid].get("label", uid) for uid in top_label_nodes}
            nx.draw_networkx_labels(G, pos, labels=labels, font_size=8.5, font_color="#111827", ax=ax)
            ax.legend(loc="upper right", frameon=False)
            note = (
                f"Node size merepresentasikan total posting akun. Warna node mengikuti narasi dominan akun. Edge pada halaman visual sudah disederhanakan untuk keterbacaan, tetapi lampiran full report tetap menyimpan relasi lengkap pada threshold {sim_threshold:.2f}."
            )
            fig.text(0.05, 0.04, note, fontsize=10, color="#334155")
        _pdf_save_fig(pdf, fig)

        # Recommendations page
        account_bullets = []
        for _, row in account_full.head(8).iterrows():
            account_bullets.append(
                f"{row['nama']} ({row['user_id']}) | avg_risk={row['avg_risk']:.1f}% | total_post={int(row['total_posts'])} | priority_post={int(row['priority_posts'])}"
            )
        _pdf_render_text_page(
            pdf,
            "Rekomendasi Strategis dan Akun Prioritas",
            subtitle="Bagian ini menerjemahkan hasil skor dan jaringan ke dalam tindak lanjut yang lebih operasional dan strategis.",
            bullets=strategic_recommendations[:10] + ["Akun prioritas:"] + account_bullets,
        )

        # Full appendices
        if include_appendices:
            priority_export = priority_full.copy()
            priority_export["final_risk_score"] = priority_export["final_risk_score"].map(lambda x: f"{x:.1f}")
            priority_export["priority_score"] = priority_export["priority_score"].map(lambda x: f"{x:.1f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                priority_export,
                "Lampiran A - Konten Prioritas Lengkap",
                {
                    "nama": "Akun",
                    "user_id": "UID",
                    "final_risk_score": "Risk %",
                    "priority_score": "Priority %",
                    "risk_level": "Level",
                    "dominant_rule_category": "Narasi",
                    "alasan_deteksi": "Indikator Sistem",
                    "saran_tindak_lanjut": "Tindak Lanjut",
                },
                rows_per_page=14,
                landscape=True,
                width_map={"Indikator Sistem": 44, "Tindak Lanjut": 44, "UID": 14, "Akun": 18, "Narasi": 18},
            )

            account_export = account_full.copy()
            account_export["avg_risk"] = account_export["avg_risk"].map(lambda x: f"{x:.1f}")
            account_export["max_risk"] = account_export["max_risk"].map(lambda x: f"{x:.1f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                account_export,
                "Lampiran B - Ringkasan Akun Lengkap",
                {
                    "nama": "Akun",
                    "user_id": "UID",
                    "total_posts": "Total Post",
                    "high_risk_posts": "Post Risiko",
                    "priority_posts": "Priority Post",
                    "avg_risk": "Avg Risk",
                    "max_risk": "Max Risk",
                    "total_engagement": "Total Engagement",
                },
                rows_per_page=18,
                landscape=True,
                width_map={"Akun": 18, "UID": 14, "Total Engagement": 18},
            )

            edge_export = edge_full.copy()
            if not edge_export.empty:
                edge_export["similarity"] = edge_export["similarity"].map(lambda x: f"{x:.2f}")
                edge_export["mean_similarity"] = edge_export["mean_similarity"].map(lambda x: f"{x:.2f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                edge_export,
                "Lampiran C - Relasi Jaringan Lengkap",
                {
                    "akun_1": "Akun 1",
                    "akun_2": "Akun 2",
                    "similarity": "Max Sim",
                    "mean_similarity": "Mean Sim",
                    "relation": "Relasi",
                    "pair_count": "Pairs",
                    "shared_terms": "Shared Terms",
                },
                rows_per_page=18,
                landscape=True,
                width_map={"Akun 1": 18, "Akun 2": 18, "Shared Terms": 36},
            )

    buffer.seek(0)
    return buffer.getvalue()


def create_executive_summary_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
    G: nx.Graph | None,
    account_clusters: Dict[str, int],
    cluster_info: Dict[int, Dict[str, str]],
    risk_threshold: float,
    priority_threshold: float,
    sim_threshold: float,
    node_size_base: int,
) -> bytes:
    return create_visual_pdf_report(
        dataset_name=dataset_name,
        df_all=df_all,
        account_summary=account_summary,
        edge_rows=edge_rows,
        strategic_recommendations=strategic_recommendations,
        G=G,
        account_clusters=account_clusters,
        cluster_info=cluster_info,
        risk_threshold=risk_threshold,
        priority_threshold=priority_threshold,
        sim_threshold=sim_threshold,
        node_size_base=node_size_base,
        include_appendices=False,
    )




# ============================================================
# EXECUTIVE INTEL BRIEF V8 OVERRIDES
# ============================================================
def build_5w1h_summary(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> Dict[str, str]:
    top_narratives = df_all["semantic_label"].value_counts().head(3)
    what = ", ".join([f"{idx} ({val} posting)" for idx, val in top_narratives.items()]) if not top_narratives.empty else "Belum ada narasi dominan yang menonjol."
    top_accounts = account_summary.head(3) if account_summary is not None else pd.DataFrame()
    who = "; ".join([f"{row['nama']} ({row['user_id']})" for _, row in top_accounts.iterrows()]) if not top_accounts.empty else "Belum ada aktor dominan yang menonjol."
    when = period_label
    where = "Facebook / dataset unggahan operator"
    why = "Narasi diprioritaskan karena memperlihatkan kombinasi delegitimasi, doktrinasi, rekrutmen, ajakan, atau amplifikasi isu yang berpotensi memengaruhi stabilitas opini digital."
    if edge_rows is not None and not edge_rows.empty:
        top_edge = edge_rows.iloc[0]
        how = f"Penyebaran terlihat melalui akun dominan, pola multi-post, dan relasi narasi serupa seperti {top_edge['akun_1']} ↔ {top_edge['akun_2']} (similarity {float(top_edge['similarity']):.2f})."
    else:
        how = "Penyebaran terutama terbaca dari pengulangan narasi pada akun multi-post dan konsistensi tema, walau relasi graf belum kuat pada threshold aktif."
    return {"What": what, "Who": who, "When": when, "Where": where, "Why": why, "How": how}


def build_intelligence_assessment(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> Dict[str, object]:
    summary = build_5w1h_summary(df_all, account_summary, edge_rows, period_label)
    top_narrative = df_all["semantic_label"].value_counts().idxmax() if not df_all.empty else "Belum terdefinisi"
    critical_count = int((df_all["risk_level"] == "Kritis").sum()) if "risk_level" in df_all.columns else 0
    high_priority = int((df_all["priority_level"].isin(["Prioritas Kritis", "Prioritas Tinggi"])).sum()) if "priority_level" in df_all.columns else 0
    anomaly_priority = int(((df_all["anomali_flag"] == "Anomali") & (df_all["priority_score"] >= 75)).sum()) if {"anomali_flag", "priority_score"}.issubset(df_all.columns) else 0
    multi_narr = int((account_summary["narrative_diversity"] >= 2).sum()) if account_summary is not None and not account_summary.empty and "narrative_diversity" in account_summary.columns else 0
    top_accounts = account_summary.head(4) if account_summary is not None else pd.DataFrame()
    watchlist = [
        f"{row['nama']} ({row['user_id']}) | narasi {row.get('dominant_narrative','-')} | avg risk {float(row['avg_risk']):.1f}%"
        for _, row in top_accounts.iterrows()
    ] if not top_accounts.empty else ["Belum ada akun watchlist yang menonjol."]

    warning_level = "Tinggi" if critical_count > 0 or high_priority >= 10 else "Sedang" if high_priority >= 3 else "Rendah"
    warning = f"Peringatan {warning_level}: narasi {str(top_narrative).lower()} menjadi isu utama pada periode {period_label}." 
    judgement = (
        f"Pada periode {period_label}, narasi {str(top_narrative).lower()} dinilai menjadi pusat gravitasi pembahasan. "
        f"Penilaian ini didasarkan pada kombinasi skor hybrid, pengulangan narasi antar akun, dan konsistensi aktor pembawa isu, bukan semata volume posting."
    )
    early_warning = [
        f"Terdapat {critical_count:,} posting berisiko kritis, {high_priority:,} posting prioritas tinggi/kritis, dan {anomaly_priority:,} posting prioritas dengan engagement anomali.",
        f"Sebanyak {multi_narr:,} entitas membawa lebih dari satu narasi, sehingga peluang pergeseran tema dari delegitimasi/doktrinasi menuju rekrutmen atau ajakan perlu dipantau.",
        "Jika akun dominan dan pasangan relasi terkuat terus berulang pada periode berikutnya, maka tingkat atensi terhadap isu perlu dinaikkan.",
    ]
    forecast = (
        "Dalam jangka pendek, isu diperkirakan tetap bertahan pada akun pembawa narasi yang sama dan muncul sebagai pengulangan tema inti. "
        "Dalam jangka menengah, narasi dapat bergeser menjadi lebih operasional apabila mulai dipadukan dengan glorifikasi, ajakan, atau rekrutmen yang lebih eksplisit."
    )
    problem_solving = [
        "Pisahkan evidensi per akun dan per narasi dominan agar paparan tidak bercampur antara isu besar, akun kunci, dan posting prioritas.",
        "Gunakan watchlist akun untuk review manual cepat, lalu dalami relasi terkuat hanya pada isu yang benar-benar relevan.",
        "Susun kontra-narasi atau bahan biltus berdasarkan isu dominan, bukan berdasarkan seluruh angka teknis dashboard.",
    ]
    analysis_lines = [
        judgement,
        f"Aktor yang paling menonjol saat ini adalah {summary['Who']}. Pola ini menunjukkan bahwa sebagian paparan narasi tidak tersebar merata, melainkan bertumpu pada akun tertentu yang berperan sebagai pembawa isu atau penguat resonansi.",
        f"False positive control tetap aktif melalui konteks kontra-radikalisme, pemberitaan, kutipan, dan negasi. Konteks ini menurunkan skor, tetapi tidak otomatis menghapus risiko jika terdapat indikator kuat atau kemiripan semantik yang tinggi.",
    ]
    follow_up = [
        "Lakukan review manual terarah pada akun watchlist dan pasangan relasi terkuat sebelum disusun menjadi produk final.",
        "Gunakan periodisasi untuk membedakan apakah isu sedang naik, stabil, atau hanya muncul karena momentum tertentu.",
        "Bila narasi dominan mulai mengarah pada delegitimasi, rekrutmen, atau ajakan, prioritaskan monitoring lanjutan dan siapkan kontra-narasi yang spesifik.",
    ]
    return {
        "warning": warning,
        "fivew1h": summary,
        "judgement": judgement,
        "early_warning": early_warning,
        "forecast": forecast,
        "problem_solving": problem_solving,
        "analysis_lines": analysis_lines,
        "follow_up": follow_up,
        "watchlist": watchlist,
    }


def build_issue_brief_sections(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, max_issues: int = 3) -> List[Dict[str, object]]:
    sections: List[Dict[str, object]] = []
    if df_all is None or df_all.empty:
        return sections
    counts = df_all["semantic_label"].fillna("Tidak terdefinisi").value_counts()
    for issue_name, _ in counts.head(max_issues).items():
        issue_df = df_all[df_all["semantic_label"].astype(str) == str(issue_name)].copy()
        if issue_df.empty:
            continue
        entity_col = "entity_id" if "entity_id" in issue_df.columns else "user_id"
        entity_ids = set(issue_df[entity_col].astype(str).tolist())
        issue_accounts = pd.DataFrame()
        if account_summary is not None and not account_summary.empty:
            issue_accounts = account_summary[account_summary["user_id"].astype(str).isin(entity_ids)].copy()
            if not issue_accounts.empty:
                issue_accounts = issue_accounts.sort_values(["avg_risk", "priority_posts", "high_risk_posts"], ascending=False)
        issue_edges = pd.DataFrame()
        if edge_rows is not None and not edge_rows.empty and {"uid_1", "uid_2"}.issubset(edge_rows.columns):
            issue_edges = edge_rows[
                edge_rows["uid_1"].astype(str).isin(entity_ids) | edge_rows["uid_2"].astype(str).isin(entity_ids)
            ].copy()
            if not issue_edges.empty:
                issue_edges = issue_edges.sort_values(["similarity", "pair_count"], ascending=False)
        assess = _brief_compose_issue_assessment(str(issue_name), issue_df, issue_accounts, issue_edges)
        sections.append({
            "issue_name": str(issue_name),
            "issue_df": issue_df,
            "issue_accounts": issue_accounts,
            "issue_edges": issue_edges,
            "query": "Dasar identifikasi: kombinasi lexicon rule-based, semantic similarity terhadap prototipe narasi, context suppression, dan priority score sistem.",
            "assessment": assess,
        })
    return sections


# -------- ReportLab executive brief helpers (refined) --------
def _rb_escape(text: object) -> str:
    txt = str(text or "")
    return (txt.replace("&", "&amp;")
               .replace("<", "&lt;")
               .replace(">", "&gt;")
               .replace("\n", "<br/>") )


def _rb_styles():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="RBTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=colors.whitesmoke, alignment=TA_LEFT, spaceAfter=8))
    styles.add(ParagraphStyle(name="RBCoverSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=12.4, leading=16, textColor=colors.HexColor("#dbeafe"), spaceAfter=6))
    styles.add(ParagraphStyle(name="RBCoverMeta", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.2, leading=13.5, textColor=colors.HexColor("#cbd5e1"), spaceAfter=3))
    styles.add(ParagraphStyle(name="RBSection", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=colors.whitesmoke, spaceAfter=2))
    styles.add(ParagraphStyle(name="RBSectionSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.4, leading=12.2, textColor=colors.HexColor("#dbeafe"), spaceAfter=0))
    styles.add(ParagraphStyle(name="RBCardTitle", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=11.6, leading=14, textColor=colors.HexColor("#0f172a"), spaceAfter=4))
    styles.add(ParagraphStyle(name="RBCardBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.4, textColor=colors.HexColor("#334155"), spaceAfter=1.8))
    styles.add(ParagraphStyle(name="RBCardBodyLight", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.1, leading=12.2, textColor=colors.HexColor("#dbeafe"), spaceAfter=1.8))
    styles.add(ParagraphStyle(name="RBBullet", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.1, leading=12.1, textColor=colors.HexColor("#1f2937"), leftIndent=10, bulletIndent=0, spaceAfter=1.5))
    styles.add(ParagraphStyle(name="RBMini", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.3, leading=10.4, textColor=colors.HexColor("#64748b"), spaceAfter=1.6))
    styles.add(ParagraphStyle(name="RBKpiLabel", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=9.0, leading=11, textColor=colors.HexColor("#dbeafe"), alignment=TA_CENTER, spaceAfter=2))
    styles.add(ParagraphStyle(name="RBKpiValue", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=17, leading=19, textColor=colors.whitesmoke, alignment=TA_CENTER, spaceAfter=2))
    styles.add(ParagraphStyle(name="RBKpiSub", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.0, leading=9.6, textColor=colors.HexColor("#cbd5e1"), alignment=TA_CENTER, spaceAfter=0))
    styles.add(ParagraphStyle(name="RBSmallHeader", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=12, textColor=colors.HexColor("#0f172a"), spaceAfter=3))
    return styles


def _rb_card(title: str, lines, width, styles, background="#f8fafc", border="#dbe4f0", title_color="#0f172a", body_style="RBCardBody", title_style="RBCardTitle", top_pad=10, bottom_pad=10, left_pad=10, right_pad=10):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    flow = [Paragraph(f'<font color="{title_color}">{_rb_escape(title)}</font>', styles[title_style]), Spacer(1, 1)]
    for line in lines or []:
        txt = str(line)
        if txt.strip().startswith('• '):
            flow.append(Paragraph(_rb_escape(txt), styles['RBBullet']))
        else:
            flow.append(Paragraph(_rb_escape(txt), styles[body_style]))
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor(background)),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor(border)),
        ('ROUNDEDCORNERS', [10,10,10,10]),
        ('LEFTPADDING', (0,0), (-1,-1), left_pad), ('RIGHTPADDING', (0,0), (-1,-1), right_pad),
        ('TOPPADDING', (0,0), (-1,-1), top_pad), ('BOTTOMPADDING', (0,0), (-1,-1), bottom_pad),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    return tbl


def _rb_kpi_card(label: str, value: str, sub: str, width: float, styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    flow = [Paragraph(_rb_escape(label), styles['RBKpiLabel']), Paragraph(_rb_escape(value), styles['RBKpiValue']), Paragraph(_rb_escape(sub), styles['RBKpiSub'])]
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0f172a')),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor('#1e293b')),
        ('ROUNDEDCORNERS', [10,10,10,10]),
        ('LEFTPADDING', (0,0), (-1,-1), 8), ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 9), ('BOTTOMPADDING', (0,0), (-1,-1), 9),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    return tbl


def _rb_section_banner(title: str, subtitle: str, styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    tbl = Table([
        [Paragraph(f'<font color="#ffffff"><b>{_rb_escape(title)}</b></font>', styles['RBSection'])],
        [Paragraph(f'<font color="#dbeafe">{_rb_escape(subtitle)}</font>', styles['RBSectionSub'])],
    ], colWidths=[540])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0b1630')),
        ('LINEBELOW', (0,1), (-1,1), 5, colors.HexColor('#991b1b')),
        ('LEFTPADDING', (0,0), (-1,-1), 14), ('RIGHTPADDING', (0,0), (-1,-1), 14),
        ('TOPPADDING', (0,0), (-1,-1), 10), ('BOTTOMPADDING', (0,0), (-1,-1), 9),
    ]))
    return tbl


def _rb_table_block(title: str, headers, rows, widths, styles, note: str | None = None):
    from reportlab.lib import colors
    from reportlab.platypus import Spacer, Table, TableStyle
    data = [headers] + rows
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8.2),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8fafc'), colors.HexColor('#eef2f7')]),
        ('LEFTPADDING', (0,0), (-1,-1), 5), ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5), ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    items = [_rb_card(title, [note] if note else [], 540, styles, background='#ffffff', border='#dbe4f0', body_style='RBMini', top_pad=7, bottom_pad=5)]
    items += [Spacer(1, 5), tbl]
    return items


def _rb_fig_to_image(fig, width_cm: float, height_cm: float | None = None):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=170, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    img.drawWidth = width_cm * cm
    if height_cm is not None:
        img.drawHeight = height_cm * cm
    else:
        ratio = img.imageHeight / float(img.imageWidth)
        img.drawHeight = img.drawWidth * ratio
    return img


def _rb_make_trend_chart(df_src: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.3, 2.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8fafc')
    if 'post_datetime' in df_src.columns and df_src['post_datetime'].notna().any():
        temp = df_src.dropna(subset=['post_datetime']).copy()
        temp['_date'] = temp['post_datetime'].dt.date
        trend = temp.groupby('_date')['post_id'].count().reset_index(name='jumlah')
        ax.plot(trend['_date'].astype(str), trend['jumlah'], color='#2563eb', linewidth=2.2, marker='o', markersize=3)
        ax.tick_params(axis='x', rotation=35, labelsize=7)
        ax.tick_params(axis='y', labelsize=7)
    else:
        ax.text(0.5, 0.5, 'Data waktu tidak tersedia', ha='center', va='center', fontsize=10, color='#64748b')
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
    ax.grid(axis='y', alpha=0.22)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def _rb_make_narrative_bar_chart(df_src: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.3, 2.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8fafc')
    vc = df_src['semantic_label'].value_counts().head(5)
    if not vc.empty:
        ax.barh(vc.index.astype(str)[::-1], vc.values[::-1], color='#16a34a')
        ax.tick_params(axis='y', labelsize=8)
        ax.tick_params(axis='x', labelsize=7)
    else:
        ax.text(0.5, 0.5, 'Tidak ada data narasi', ha='center', va='center', fontsize=10, color='#64748b')
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
    ax.grid(axis='x', alpha=0.22)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def _rb_make_risk_donut_chart(df_src: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(3.1, 3.1))
    fig.patch.set_facecolor('white')
    risk_dist = df_src['risk_level'].value_counts().reindex(['Kritis','Tinggi','Sedang','Rendah'], fill_value=0)
    if risk_dist.sum() > 0:
        colors_map = ['#991b1b', '#dc2626', '#f59e0b', '#22c55e']
        wedges, _ = ax.pie(risk_dist.values, colors=colors_map, startangle=90, wedgeprops=dict(width=0.40, edgecolor='white'))
        ax.legend(wedges, [f'{k} ({v})' for k,v in risk_dist.items() if v>0], fontsize=7, loc='center left', bbox_to_anchor=(1.0,0.5), frameon=False)
    else:
        ax.text(0.5, 0.5, 'Tidak ada data', ha='center', va='center', fontsize=10, color='#64748b')
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
    fig.tight_layout()
    return fig


def _rb_make_top_accounts_chart(account_summary: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.3, 2.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8fafc')
    temp = account_summary.head(5).sort_values('avg_risk') if account_summary is not None and not account_summary.empty else pd.DataFrame()
    if not temp.empty:
        ax.barh(temp['nama'].astype(str), temp['avg_risk'], color='#dc2626')
        ax.tick_params(axis='y', labelsize=8)
        ax.tick_params(axis='x', labelsize=7)
    else:
        ax.text(0.5, 0.5, 'Tidak ada akun prioritas', ha='center', va='center', fontsize=10, color='#64748b')
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
    ax.grid(axis='x', alpha=0.22)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def _rb_make_relations_chart(edge_rows: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.3, 2.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8fafc')
    temp = edge_rows.head(5) if edge_rows is not None and not edge_rows.empty else pd.DataFrame()
    if not temp.empty:
        labels = [f"{shorten(str(a), 16, placeholder='…')} ↔ {shorten(str(b), 16, placeholder='…')}" for a,b in zip(temp['akun_1'], temp['akun_2'])]
        ax.barh(labels[::-1], temp['similarity'].astype(float).tolist()[::-1], color='#2563eb')
        ax.tick_params(axis='y', labelsize=7)
        ax.tick_params(axis='x', labelsize=7)
    else:
        ax.text(0.5, 0.5, 'Belum ada relasi kuat', ha='center', va='center', fontsize=10, color='#64748b')
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight='bold', color='#0f172a')
    ax.grid(axis='x', alpha=0.22)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def _rb_cover_page_story(dataset_name: str, period_label: str, styles):
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle, Image
    story = [Spacer(1, 3.3*cm)]
    if os.path.exists(LOGO_PATH):
        try:
            img = Image(LOGO_PATH)
            img.drawHeight = 1.9*cm
            img.drawWidth = 1.9*cm
            story += [img, Spacer(1, 0.2*cm)]
        except Exception:
            pass
    story += [Paragraph('ANALISIS NARASI RADIKAL DIGITAL', styles['RBTitle'])]
    story += [Paragraph('Hasil Analisis Narasi Radikal Digital Berbasis Sistem Analitik', styles['RBCoverSub'])]
    story += [Spacer(1, 0.25*cm)]
    story += [Paragraph('<font size="30"><b>INTEL BRIEF</b></font>', styles['RBTitle'])]
    story += [Paragraph('Produk strategis, rapi, dan terstruktur untuk paparan pimpinan', styles['RBCoverSub'])]
    story += [Spacer(1, 0.45*cm)]
    left = _rb_card('Profil Analisis', [f'Dataset: {dataset_name}', f'Periode analisis: {period_label}', 'Sumber data: unggahan operator / dashboard'], 252, styles, background='#101d39', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')
    right = _rb_card('Karakter Produk', ['Ringkasan berfokus pada warning utama, isu prioritas, judgement intelijen, early warning, forecasting, problem solving, akun watchlist, dan lampiran singkat.', 'Grafik dibatasi hanya pada visual yang paling penting agar cepat dipahami pimpinan.'], 252, styles, background='#101d39', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')
    grid = Table([[left, right]], colWidths=[264,264])
    grid.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [grid, Spacer(1, 0.35*cm)]
    footer = _rb_card('Identitas Produk', ['Badan Intelijen Negara', datetime.now().strftime('Jakarta, %d %B %Y')], 540, styles, background='#0c1630', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight')
    story += [footer, PageBreak()]
    return story


def _rb_sistematika_story(styles):
    from reportlab.platypus import PageBreak, Spacer
    story = [_rb_section_banner('Sistematika', 'Alur singkat produk paparan untuk pimpinan', styles), Spacer(1, 10)]
    items = [
        ('1', 'Executive Warning', 'Peringatan utama, judgement inti, dan titik perhatian pimpinan.'),
        ('2', 'Situasi Strategis 5W+1H', 'What, Who, When, Where, Why, dan How yang diperdalam dengan analisis.'),
        ('3', 'Perkembangan Narasi Prioritas', 'Ringkasan isu utama dengan grafik singkat, akun, dan relasi kunci.'),
        ('4', 'Akun dan Jejaring Prioritas', 'Watchlist akun dan relasi terkuat untuk pendalaman cepat.'),
        ('5', 'Implikasi, Forecast, dan Tindak Lanjut', 'Early warning, forecasting, dan opsi problem solving.'),
        ('6', 'Lampiran Singkat', 'Konten prioritas untuk dukung paparan dan verifikasi cepat.'),
    ]
    for no, title, desc in items:
        story += [_rb_card(f'{no}. {title}', [desc], 540, styles, background='#f8fafc', border='#dbe4f0') , Spacer(1, 6)]
    story += [PageBreak()]
    return story


def _rb_warning_story(intel: dict, df_all: pd.DataFrame, account_summary: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    total_posts = len(df_all)
    total_entities = int(df_all['entity_id'].nunique()) if 'entity_id' in df_all.columns else int(df_all['user_id'].nunique())
    critical_count = int((df_all['risk_level'] == 'Kritis').sum()) if 'risk_level' in df_all.columns else 0
    prio_count = int((df_all['priority_score'] >= 75).sum()) if 'priority_score' in df_all.columns else 0
    story = [_rb_section_banner('Executive Warning', intel.get('warning','-'), styles), Spacer(1, 10)]
    kpi_row = Table([[ 
        _rb_kpi_card('Total Post', f'{total_posts:,}', 'baris dianalisis', 126, styles),
        _rb_kpi_card('Entitas', f'{total_entities:,}', 'akun / entitas', 126, styles),
        _rb_kpi_card('High Risk', f'{critical_count:,}', 'post berisiko tinggi', 126, styles),
        _rb_kpi_card('Prioritas', f'{prio_count:,}', 'konten investigasi', 126, styles),
    ]], colWidths=[132,132,132,132])
    kpi_row.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    story += [kpi_row, Spacer(1, 10)]
    charts = Table([[ 
        _rb_fig_to_image(_rb_make_trend_chart(df_all, 'Tren Exposure'), 8.7, 4.7),
        _rb_fig_to_image(_rb_make_narrative_bar_chart(df_all, 'Narasi Dominan'), 8.7, 4.7),
    ]], colWidths=[255,255])
    charts.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [charts, Spacer(1, 10)]
    left = _rb_card('Judgement Utama', [intel.get('judgement','-')], 252, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412')
    right = _rb_card('Titik Perhatian Pimpinan', intel.get('watchlist', [])[:4], 252, styles)
    block = Table([[left, right]], colWidths=[264,264])
    block.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [block, Spacer(1, 8)]
    story += [_rb_card('Catatan Pembacaan', ['Angka dipakai sebagai indikator dukung. Fokus utama paparan adalah arah narasi, aktor pembawa isu, dan indikasi eskalasi yang perlu menjadi perhatian pimpinan.'], 540, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75')]
    story += [PageBreak()]
    return story


def _rb_5w1h_story(intel: dict, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    five = intel.get('fivew1h', {})
    story = [_rb_section_banner('Situasi Strategis 5W + 1H', '5W+1H dipakai sebagai kerangka ringkas, lalu diperdalam dengan judgement, early warning, forecasting, dan problem solving.', styles), Spacer(1, 10)]
    rows = [
        [_rb_card('What', [five.get('What','-')], 252, styles), _rb_card('Who', [five.get('Who','-')], 252, styles)],
        [_rb_card('When', [five.get('When','-')], 252, styles), _rb_card('Where', [five.get('Where','-')], 252, styles)],
        [_rb_card('Why', [five.get('Why','-')], 252, styles), _rb_card('How', [five.get('How','-')], 252, styles)],
    ]
    grid = Table(rows, colWidths=[264,264])
    grid.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),6),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [grid, Spacer(1, 6)]
    story += [_rb_card('Judgement', [intel.get('judgement','-')], 540, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'), Spacer(1, 7)]
    ew_lines = intel.get('early_warning', [])[:3] or ['Belum ada early warning dominan.']
    story += [_rb_card('Early Warning', ew_lines, 540, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'), Spacer(1, 7)]
    story += [_rb_card('Forecasting', [intel.get('forecast','-')], 540, styles), Spacer(1, 7)]
    story += [_rb_card('Problem Solving', intel.get('problem_solving', []), 540, styles), PageBreak()]
    return story


def _rb_issue_story(section: dict, period_label: str, idx: int, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    issue_df = section['issue_df']
    issue_accounts = section['issue_accounts']
    issue_edges = section['issue_edges']
    assess = section['assessment']
    entity_count = int(issue_df['entity_id'].nunique()) if 'entity_id' in issue_df.columns else int(issue_df['user_id'].nunique())
    prio_count = int((issue_df['priority_score'] >= 75).sum()) if 'priority_score' in issue_df.columns else 0
    avg_risk = float(issue_df['final_risk_score'].mean()) if 'final_risk_score' in issue_df.columns and not issue_df.empty else 0.0
    story = [_rb_section_banner(f'Perkembangan Narasi Prioritas {idx}', section['issue_name'], styles), Spacer(1, 8)]
    story += [_rb_card('Dasar Identifikasi', [section.get('query','-')], 540, styles, background='#ffffff', border='#dbe4f0', body_style='RBMini', top_pad=7, bottom_pad=6), Spacer(1, 8)]
    kpi = Table([[ 
        _rb_kpi_card('Posting', f'{len(issue_df):,}', 'volume isu', 126, styles),
        _rb_kpi_card('Entitas', f'{entity_count:,}', 'akun / entitas', 126, styles),
        _rb_kpi_card('Priority', f'{prio_count:,}', 'konten prioritas', 126, styles),
        _rb_kpi_card('Avg Risk', f'{avg_risk:.1f}%', 'rata-rata risiko', 126, styles),
    ]], colWidths=[132,132,132,132])
    kpi.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    story += [kpi, Spacer(1, 8)]
    charts = Table([[ 
        _rb_fig_to_image(_rb_make_trend_chart(issue_df, 'Tren Isu'), 8.7, 4.7),
        _rb_fig_to_image(_rb_make_top_accounts_chart(issue_accounts, 'Top Akun Prioritas'), 8.7, 4.7),
    ]], colWidths=[255,255])
    charts.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [charts, Spacer(1, 8)]
    top_acc = [assess.get('top_account','-')]
    if issue_accounts is not None and not issue_accounts.empty:
        top_acc += [f"{row['nama']} | avg risk {float(row['avg_risk']):.1f}% | prioritas {int(row.get('priority_posts',0))}" for _, row in issue_accounts.head(2).iterrows()]
    top_edge = ['Belum ada relasi kunci.']
    if issue_edges is not None and not issue_edges.empty:
        top_edge = [f"{row['akun_1']} ↔ {row['akun_2']} | similarity {float(row['similarity']):.2f} | pairs {int(row.get('pair_count',0))}" for _, row in issue_edges.head(3).iterrows()]
    grid = Table([
        [_rb_card('Judgement Intelijen', [assess.get('judgement','-')], 252, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412'), _rb_card('Akun dan Relasi Kunci', top_acc + top_edge[:2], 252, styles)],
        [_rb_card('Early Warning', assess.get('early_warning', [])[:3], 252, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75'), _rb_card('Forecasting & Problem Solving', [assess.get('forecast','-'), assess.get('problem_solving','-')], 252, styles)],
    ], colWidths=[264,264])
    grid.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),6),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [grid, PageBreak()]
    return story


def _rb_account_network_story(account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    story = [_rb_section_banner('Akun dan Jejaring Prioritas', f'Snapshot periode {period_label}', styles), Spacer(1, 8)]
    story += [_rb_card('Pengantar Pembacaan', ['Halaman ini dirancang untuk memudahkan pimpinan melihat siapa aktor paling menonjol dan relasi apa yang paling relevan. Grafik dibatasi pada watchlist akun dan pasangan relasi terkuat.'], 540, styles, background='#ffffff', border='#dbe4f0'), Spacer(1, 8)]
    charts = Table([[ 
        _rb_fig_to_image(_rb_make_top_accounts_chart(account_summary, 'Watchlist Akun'), 8.7, 4.7),
        _rb_fig_to_image(_rb_make_relations_chart(edge_rows, 'Relasi Terkuat'), 8.7, 4.7),
    ]], colWidths=[255,255])
    charts.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [charts, Spacer(1, 8)]
    watch_rows = []
    if account_summary is not None and not account_summary.empty:
        for _, row in account_summary.head(8).iterrows():
            watch_rows.append([shorten(str(row['nama']), 22, placeholder='…'), str(row['user_id']), shorten(str(row.get('dominant_narrative','-')), 20, placeholder='…'), f"{float(row['avg_risk']):.1f}%", str(int(row.get('priority_posts',0)))])
    else:
        watch_rows.append(['-','-','-','-','-'])
    story += _rb_table_block('Watchlist Entitas', ['Akun','UID/Entitas','Narasi Dominan','Avg Risk','Priority'], watch_rows, [110,90,160,70,80], styles, note='Akun dipilih berdasarkan kombinasi avg risk, priority post, dan konsistensi narasi.')
    story += [Spacer(1, 8)]
    rel_rows = []
    if edge_rows is not None and not edge_rows.empty:
        for _, row in edge_rows.head(8).iterrows():
            rel_rows.append([shorten(str(row['akun_1']), 20, placeholder='…'), shorten(str(row['akun_2']), 20, placeholder='…'), f"{float(row['similarity']):.2f}", str(int(row.get('pair_count',0))), shorten(str(row.get('shared_terms','-')), 22, placeholder='…')])
    else:
        rel_rows.append(['-','-','-','-','-'])
    story += _rb_table_block('Relasi Jejaring Prioritas', ['Akun 1','Akun 2','Similarity','Pairs','Shared Terms'], rel_rows, [110,110,70,55,165], styles, note='Pasangan ini membantu membaca kedekatan narasi dan potensi penguatan antarakun.')
    story += [PageBreak()]
    return story


def _rb_followup_story(intel: dict, recommendations: list[str], styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    story = [_rb_section_banner('Implikasi, Forecast, dan Tindak Lanjut', 'Arah tindakan strategis yang paling relevan untuk pimpinan dan operator.', styles), Spacer(1, 8)]
    top_left = _rb_card('Implikasi Intelijen', intel.get('analysis_lines', [])[:3], 252, styles, background='#fff7ed', border='#fed7aa', title_color='#9a3412')
    top_right = _rb_card('Tindak Lanjut Utama', intel.get('follow_up', [])[:3], 252, styles, background='#ecfeff', border='#a5f3fc', title_color='#155e75')
    grid1 = Table([[top_left, top_right]], colWidths=[264,264])
    grid1.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [grid1, Spacer(1, 8)]
    story += [_rb_card('Forecasting', [intel.get('forecast','-')], 540, styles), Spacer(1, 8)]
    story += [_rb_card('Problem Solving Operasional', intel.get('problem_solving', []) + recommendations[:2], 540, styles), Spacer(1, 8)]
    action_cards = Table([[ 
        _rb_card('Monitoring', ['Pantau kontinuitas isu dan akun yang berulang.'], 124, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'),
        _rb_card('Review Manual', ['Validasi posting prioritas dan relasi terkuat.'], 124, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'),
        _rb_card('Kontra Narasi', ['Susun respons tematik sesuai narasi dominan.'], 124, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'),
        _rb_card('Pendalaman', ['Dalami akun kunci, intensitas, dan pergeseran tema.'], 124, styles, background='#0f172a', border='#1e293b', title_color='#f8fafc', body_style='RBCardBodyLight'),
    ]], colWidths=[132,132,132,132])
    action_cards.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    story += [action_cards, Spacer(1, 8)]
    story += [_rb_card('Catatan Penggunaan', ['Brief ini dipakai sebagai produk paparan dan arahan awal. Keputusan final tetap memerlukan review manual pada evidensi utama. False positive control harus dibaca berdampingan dengan indikator kuat sehingga hasil sistem tidak dinilai secara mekanis.'], 540, styles, background='#f8fafc', border='#dbe4f0'), PageBreak()]
    return story


def _rb_watchlist_story(top_posts: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer
    story = [_rb_section_banner('Lampiran Singkat', 'Konten prioritas untuk mendukung paparan dan memudahkan verifikasi cepat.', styles), Spacer(1, 8)]
    if top_posts is None or top_posts.empty:
        story += [_rb_card('Konten Prioritas', ['Belum ada konten prioritas yang dapat ditampilkan.'], 540, styles)]
        return story
    for _, row in top_posts.head(6).iterrows():
        title = f"{row.get('nama','-')} | {row.get('semantic_label','-')} | Risk {float(row.get('final_risk_score',0)):.1f}%"
        excerpt = shorten(str(row.get('isi_postingan','-')), width=260, placeholder='…')
        det = shorten(str(row.get('alasan_deteksi','-')), width=200, placeholder='…')
        story += [_rb_card(title, [excerpt, f'Indikator Sistem: {det}'], 540, styles, background='#f8fafc', border='#dbe4f0'), Spacer(1, 7)]
    story += [PageBreak()]
    return story


def _create_intelligence_brief_pdf_report_reportlab(dataset_name: str, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate
    buffer = io.BytesIO()
    styles = _rb_styles()
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=3)
    top_posts = df_all.sort_values(['priority_score','final_risk_score','total_engagement'], ascending=False).head(6).copy() if df_all is not None and not df_all.empty else pd.DataFrame()
    recommendations = build_strategic_recommendations(df_all, account_summary, edge_rows)
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.15*cm, rightMargin=1.15*cm, topMargin=0.95*cm, bottomMargin=0.95*cm)

    def on_first_page(canvas, doc):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(colors.HexColor('#08111f')); canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#0c1630')); canvas.rect(18, 26, w-36, h-52, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#991b1b')); canvas.rect(18, h-104, w-36, 9, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#2563eb')); canvas.rect(18, h-117, w-36, 6, fill=1, stroke=0)
        canvas.restoreState()

    def on_later_pages(canvas, doc):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(colors.white); canvas.rect(0, 0, w, h, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#0f172a')); canvas.rect(0, h-28, w, 28, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor('#991b1b')); canvas.rect(0, h-33, w, 5, fill=1, stroke=0)
        canvas.setFont('Helvetica', 8); canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawRightString(w-24, 15, f'Halaman {canvas.getPageNumber()}')
        canvas.restoreState()

    story = []
    story += _rb_cover_page_story(dataset_name, period_label, styles)
    story += _rb_sistematika_story(styles)
    story += _rb_warning_story(intel, df_all, account_summary, period_label, styles)
    story += _rb_5w1h_story(intel, styles)
    for idx, section in enumerate(issue_sections, start=1):
        story += _rb_issue_story(section, period_label, idx, styles)
    story += _rb_account_network_story(account_summary, edge_rows, period_label, styles)
    story += _rb_followup_story(intel, recommendations, styles)
    story += _rb_watchlist_story(top_posts, styles)
    doc.build(story, onFirstPage=on_first_page, onLaterPages=on_later_pages)
    buffer.seek(0)
    return buffer.getvalue()


def create_intelligence_brief_pdf_report(dataset_name: str, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> bytes:
    if HAS_REPORTLAB:
        try:
            return _create_intelligence_brief_pdf_report_reportlab(dataset_name, df_all, account_summary, edge_rows, period_label)
        except Exception:
            pass
    # fallback lama bila reportlab bermasalah
    buffer = io.BytesIO()
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=3)
    top_posts = df_all.sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False).head(6).copy() if df_all is not None and not df_all.empty else pd.DataFrame()
    with PdfPages(buffer) as pdf:
        _pdf_save_fig(pdf, _pdf_make_brief_cover_page(dataset_name, period_label))
        _pdf_save_fig(pdf, _pdf_make_brief_sistematika_page())
        _pdf_save_fig(pdf, _pdf_make_warning_summary_page(intel, df_all, account_summary, period_label))
        _pdf_save_fig(pdf, _pdf_make_5w1h_cards_page(intel.get("fivew1h", {})))
        try:
            _pdf_save_fig(pdf, _pdf_make_momentum_summary_page(build_momentum_insight(df_all), period_label))
        except Exception:
            pass
        for idx, section in enumerate(issue_sections, start=1):
            _pdf_save_fig(pdf, _pdf_make_issue_story_page(section, period_label, idx))
        _pdf_save_fig(pdf, _pdf_make_network_priority_page(account_summary, edge_rows, period_label))
        _pdf_save_fig(pdf, _pdf_make_followup_action_page(intel, build_strategic_recommendations(df_all, account_summary, edge_rows)))
        _pdf_save_fig(pdf, _pdf_make_content_watchlist_page(top_posts))
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# STRATEGIC CYBER INTELLIGENCE BRIEF OVERRIDES
# Revisi: dark terminal style, decision brief, risk matrix, tiered watchlist,
# forecasting scenario, action plan, evidence code, logo BIN saja.
# ============================================================

def _sb_escape(text: object) -> str:
    txt = str(text or "")
    return (
        txt.replace("&", "&amp;")
           .replace("<", "&lt;")
           .replace(">", "&gt;")
           .replace("\n", "<br/>")
    )


def _sb_short(text: object, width: int = 90) -> str:
    return shorten(str(text or "-"), width=width, placeholder="...")


def _sb_safe_df(df_obj) -> pd.DataFrame:
    return df_obj if isinstance(df_obj, pd.DataFrame) else pd.DataFrame()


def _sb_pct(value) -> str:
    try:
        return f"{float(value):.1f}%"
    except Exception:
        return "0.0%"


def _sb_styles():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SBCoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=31, leading=36, textColor=colors.whitesmoke,
        alignment=TA_CENTER, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="SBCoverSub", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=13, leading=17, textColor=colors.HexColor("#cbd5e1"),
        alignment=TA_CENTER, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="SBTerminalMini", parent=styles["BodyText"], fontName="Courier",
        fontSize=8.4, leading=10.6, textColor=colors.HexColor("#93c5fd"),
        alignment=TA_LEFT, spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="SBTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=22, leading=25, textColor=colors.whitesmoke,
        alignment=TA_LEFT, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="SBSub", parent=styles["BodyText"], fontName="Courier",
        fontSize=8.7, leading=11, textColor=colors.HexColor("#93c5fd"),
        alignment=TA_LEFT, spaceAfter=0,
    ))
    styles.add(ParagraphStyle(
        name="SBCardTitle", parent=styles["BodyText"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=13.5, textColor=colors.whitesmoke,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="SBCardBody", parent=styles["BodyText"], fontName="Courier",
        fontSize=8.7, leading=11.3, textColor=colors.HexColor("#dbeafe"),
        spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="SBCardBodySmall", parent=styles["BodyText"], fontName="Courier",
        fontSize=7.7, leading=9.6, textColor=colors.HexColor("#cbd5e1"),
        spaceAfter=1.5,
    ))
    styles.add(ParagraphStyle(
        name="SBKpiLabel", parent=styles["BodyText"], fontName="Courier-Bold",
        fontSize=8, leading=9.5, textColor=colors.HexColor("#93c5fd"),
        alignment=TA_CENTER, spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="SBKpiValue", parent=styles["BodyText"], fontName="Helvetica-Bold",
        fontSize=26, leading=29, textColor=colors.whitesmoke,
        alignment=TA_CENTER, spaceAfter=1,
    ))
    styles.add(ParagraphStyle(
        name="SBKpiSub", parent=styles["BodyText"], fontName="Courier",
        fontSize=7.2, leading=8.5, textColor=colors.HexColor("#cbd5e1"),
        alignment=TA_CENTER, spaceAfter=0,
    ))
    styles.add(ParagraphStyle(
        name="SBTable", parent=styles["BodyText"], fontName="Courier",
        fontSize=7.2, leading=8.6, textColor=colors.HexColor("#dbeafe"),
        spaceAfter=0,
    ))
    styles.add(ParagraphStyle(
        name="SBTableHeader", parent=styles["BodyText"], fontName="Helvetica-Bold",
        fontSize=7.4, leading=8.8, textColor=colors.whitesmoke,
        alignment=TA_CENTER, spaceAfter=0,
    ))
    return styles


def _sb_page_title(title: str, subtitle: str, styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    tbl = Table([
        [Paragraph(_sb_escape(title).upper(), styles["SBTitle"])],
        [Paragraph(_sb_escape(subtitle), styles["SBSub"])],
    ], colWidths=[540])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#111827")),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor("#1d4ed8")),
        ("LINEBELOW", (0,1), (-1,1), 2.2, colors.HexColor("#1d4ed8")),
        ("LEFTPADDING", (0,0), (-1,-1), 12),
        ("RIGHTPADDING", (0,0), (-1,-1), 12),
        ("TOPPADDING", (0,0), (-1,-1), 9),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    return tbl


def _sb_card(title: str, lines, width, styles, border="#1d4ed8", background="#0b1220", title_color="#f8fafc", body_style="SBCardBody", top_pad=9, bottom_pad=9):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    if lines is None:
        lines = []
    if isinstance(lines, str):
        lines = [lines]
    flow = [Paragraph(f'<font color="{title_color}">{_sb_escape(title)}</font>', styles["SBCardTitle"]), Spacer(1, 1)]
    for line in lines:
        if isinstance(line, (list, tuple)):
            for item in line:
                flow.append(Paragraph("[ ] " + _sb_escape(item), styles[body_style]))
        else:
            txt = str(line)
            prefix = "" if txt.strip().startswith(("[", "01.", "02.", "03.", "04.", "EV-")) else ""
            flow.append(Paragraph(prefix + _sb_escape(txt), styles[body_style]))
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor(background)),
        ("BOX", (0,0), (-1,-1), 0.75, colors.HexColor(border)),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), top_pad),
        ("BOTTOMPADDING", (0,0), (-1,-1), bottom_pad),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    return tbl


def _sb_kpi(label: str, value: str, sub: str, width: float, styles, accent="#1d4ed8"):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    flow = [
        Paragraph(_sb_escape(label).upper(), styles["SBKpiLabel"]),
        Paragraph(_sb_escape(value), styles["SBKpiValue"]),
        Paragraph(_sb_escape(sub).upper(), styles["SBKpiSub"]),
    ]
    tbl = Table([[flow]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#0b1220")),
        ("BOX", (0,0), (-1,-1), 0.9, colors.HexColor(accent)),
        ("LINEABOVE", (0,0), (-1,0), 2.2, colors.HexColor(accent)),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("RIGHTPADDING", (0,0), (-1,-1), 7),
        ("TOPPADDING", (0,0), (-1,-1), 9),
        ("BOTTOMPADDING", (0,0), (-1,-1), 9),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    return tbl


def _sb_table(headers, rows, widths, styles, header_bg="#123a5a", grid="#1d4ed8"):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    data = [[Paragraph(_sb_escape(h), styles["SBTableHeader"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(_sb_escape(cell), styles["SBTable"]) for cell in row])
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(header_bg)),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#0b1220")),
        ("GRID", (0,0), (-1,-1), 0.45, colors.HexColor(grid)),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    return tbl


def _sb_fig_to_image(fig, width_cm: float, height_cm: float | None = None):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    img.drawWidth = width_cm * cm
    if height_cm is not None:
        img.drawHeight = height_cm * cm
    else:
        ratio = img.imageHeight / float(img.imageWidth)
        img.drawHeight = img.drawWidth * ratio
    return img


def _sb_canvas_background(canvas, doc, cover=False):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    w, h = A4
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#070b10"))
    canvas.rect(0, 0, w, h, fill=1, stroke=0)
    # subtle terminal grid
    canvas.setStrokeColor(colors.HexColor("#102233"))
    canvas.setLineWidth(0.28)
    step = 38
    x = 0
    while x <= w:
        canvas.line(x, 0, x, h)
        x += step
    y = 0
    while y <= h:
        canvas.line(0, y, w, y)
        y += step
    canvas.setStrokeColor(colors.HexColor("#1d4ed8"))
    canvas.setLineWidth(0.65)
    canvas.rect(20, 24, w-40, h-48, fill=0, stroke=1)
    canvas.setStrokeColor(colors.HexColor("#334155"))
    canvas.setLineWidth(0.35)
    canvas.rect(28, 32, w-56, h-64, fill=0, stroke=1)
    if not cover:
        canvas.setFont("Courier", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(28, h-18, "SECURE INTELLIGENCE TERMINAL")
        canvas.drawRightString(w-28, 18, f"Badan Intelijen Negara | Halaman {canvas.getPageNumber()}")
    canvas.restoreState()


def _sb_top_narrative(df_all: pd.DataFrame) -> str:
    df_all = _sb_safe_df(df_all)
    if df_all.empty or "semantic_label" not in df_all.columns:
        return "Belum terdefinisi"
    vc = df_all["semantic_label"].fillna("Tidak terdefinisi").astype(str).value_counts()
    return str(vc.idxmax()) if not vc.empty else "Belum terdefinisi"


def _sb_count_high_risk(df_all: pd.DataFrame) -> int:
    df_all = _sb_safe_df(df_all)
    if df_all.empty:
        return 0
    if "risk_level" in df_all.columns:
        return int(df_all["risk_level"].isin(["Kritis", "Tinggi"]).sum())
    if "final_risk_score" in df_all.columns:
        return int((pd.to_numeric(df_all["final_risk_score"], errors="coerce").fillna(0) >= 65).sum())
    return 0


def _sb_count_critical(df_all: pd.DataFrame) -> int:
    df_all = _sb_safe_df(df_all)
    if df_all.empty:
        return 0
    if "risk_level" in df_all.columns:
        return int((df_all["risk_level"] == "Kritis").sum())
    if "final_risk_score" in df_all.columns:
        return int((pd.to_numeric(df_all["final_risk_score"], errors="coerce").fillna(0) >= 80).sum())
    return 0


def _sb_count_priority(df_all: pd.DataFrame) -> int:
    df_all = _sb_safe_df(df_all)
    if df_all.empty:
        return 0
    if "priority_score" in df_all.columns:
        return int((pd.to_numeric(df_all["priority_score"], errors="coerce").fillna(0) >= 75).sum())
    if "priority_level" in df_all.columns:
        return int(df_all["priority_level"].isin(["Prioritas Kritis", "Prioritas Tinggi"]).sum())
    return 0


def _sb_count_anomaly(df_all: pd.DataFrame) -> int:
    df_all = _sb_safe_df(df_all)
    if df_all.empty or "anomali_flag" not in df_all.columns:
        return 0
    return int((df_all["anomali_flag"].astype(str) == "Anomali").sum())


def _sb_confidence_level(df_all: pd.DataFrame, edge_rows: pd.DataFrame) -> str:
    score = 0
    if len(_sb_safe_df(df_all)) >= 80:
        score += 1
    if _sb_count_priority(df_all) >= 10:
        score += 1
    if _sb_count_critical(df_all) > 0:
        score += 1
    if not _sb_safe_df(edge_rows).empty:
        score += 1
    if score >= 3:
        return "Sedang-Tinggi"
    if score >= 2:
        return "Sedang"
    return "Rendah-Sedang"


def _sb_decision_needed(df_all: pd.DataFrame, account_summary: pd.DataFrame) -> list[str]:
    critical = _sb_count_critical(df_all)
    priority = _sb_count_priority(df_all)
    top_narrative = _sb_top_narrative(df_all)
    tier1_count = 0
    acct = _sb_safe_df(account_summary)
    if not acct.empty:
        risk = pd.to_numeric(acct.get("avg_risk", 0), errors="coerce").fillna(0)
        prio = pd.to_numeric(acct.get("priority_posts", 0), errors="coerce").fillna(0)
        tier1_count = int(((risk >= 80) | (prio >= 3)).sum())
    return [
        f"01. Setujui monitoring lanjutan terhadap {max(tier1_count, 1)} akun Tier 1 / akun paling berisiko.",
        f"02. Arahkan review manual terhadap {critical} posting kritis dan {priority} konten prioritas.",
        f"03. Tugaskan kontra-narasi tematik pada isu dominan: {top_narrative}.",
        "04. Pantau pergeseran narasi menuju ajakan, glorifikasi, rekrutmen, atau migrasi kanal tertutup.",
    ]


def _sb_key_takeaways(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> list[str]:
    df_all = _sb_safe_df(df_all)
    top_narrative = _sb_top_narrative(df_all)
    critical = _sb_count_critical(df_all)
    priority = _sb_count_priority(df_all)
    anomaly = _sb_count_anomaly(df_all)
    top_account = "belum teridentifikasi"
    acct = _sb_safe_df(account_summary)
    if not acct.empty:
        top_account = f"{acct.iloc[0].get('nama','-')} ({acct.iloc[0].get('user_id','-')})"
    edge_msg = "Belum ada relasi kuat yang stabil pada threshold aktif."
    edges = _sb_safe_df(edge_rows)
    if not edges.empty:
        e = edges.iloc[0]
        edge_msg = f"Relasi terkuat: {e.get('akun_1','-')} - {e.get('akun_2','-')} (similarity {float(e.get('similarity',0)):.2f})."
    return [
        f"Narasi {top_narrative} menjadi pusat gravitasi periode {period_label}.",
        f"Terdapat {critical} posting kritis, {priority} konten prioritas, dan {anomaly} konten dengan engagement anomali.",
        f"Aktor paling menonjol saat ini: {top_account}; perlu dijadikan pintu masuk review manual.",
        edge_msg,
        "Tindak lanjut utama: review manual, monitoring akun Tier 1, pendalaman relasi, dan kontra-narasi berbasis isu dominan.",
    ]


def _sb_likelihood_level(post_count: int, entity_count: int, anomaly_count: int) -> tuple[str, int]:
    score = 0
    score += 2 if post_count >= 40 else 1 if post_count >= 15 else 0
    score += 2 if entity_count >= 20 else 1 if entity_count >= 8 else 0
    score += 2 if anomaly_count >= 5 else 1 if anomaly_count >= 1 else 0
    if score >= 5:
        return "Tinggi", score
    if score >= 3:
        return "Sedang", score
    return "Rendah", score


def _sb_impact_level(avg_risk: float, priority_count: int, high_risk_count: int) -> tuple[str, int]:
    score = 0
    score += 2 if avg_risk >= 70 else 1 if avg_risk >= 45 else 0
    score += 2 if priority_count >= 8 else 1 if priority_count >= 3 else 0
    score += 2 if high_risk_count >= 5 else 1 if high_risk_count >= 1 else 0
    if score >= 5:
        return "Tinggi", score
    if score >= 3:
        return "Sedang", score
    return "Rendah", score


def _sb_build_risk_matrix(df_all: pd.DataFrame) -> pd.DataFrame:
    df_all = _sb_safe_df(df_all)
    if df_all.empty or "semantic_label" not in df_all.columns:
        return pd.DataFrame(columns=["Narasi", "Volume", "Entitas", "Avg Risk", "Likelihood", "Impact", "Risk Level", "Prioritas"])
    rows = []
    for label, grp in df_all.groupby(df_all["semantic_label"].fillna("Tidak terdefinisi").astype(str)):
        post_count = int(len(grp))
        entity_col = "entity_id" if "entity_id" in grp.columns else "user_id"
        entity_count = int(grp[entity_col].nunique()) if entity_col in grp.columns else 0
        avg_risk = float(pd.to_numeric(grp.get("final_risk_score", 0), errors="coerce").fillna(0).mean()) if len(grp) else 0
        priority_count = int((pd.to_numeric(grp.get("priority_score", 0), errors="coerce").fillna(0) >= 75).sum()) if "priority_score" in grp.columns else 0
        high_risk_count = int((pd.to_numeric(grp.get("final_risk_score", 0), errors="coerce").fillna(0) >= 65).sum()) if "final_risk_score" in grp.columns else 0
        anomaly_count = int((grp.get("anomali_flag", pd.Series([], dtype=str)).astype(str) == "Anomali").sum()) if "anomali_flag" in grp.columns else 0
        like_label, like_score = _sb_likelihood_level(post_count, entity_count, anomaly_count)
        impact_label, impact_score = _sb_impact_level(avg_risk, priority_count, high_risk_count)
        combined = like_score + impact_score
        if combined >= 8:
            risk_level = "Tinggi"
        elif combined >= 5:
            risk_level = "Sedang"
        else:
            risk_level = "Rendah"
        rows.append({
            "Narasi": label,
            "Volume": post_count,
            "Entitas": entity_count,
            "Avg Risk": avg_risk,
            "Priority Count": priority_count,
            "High Risk Count": high_risk_count,
            "Anomaly Count": anomaly_count,
            "Likelihood": like_label,
            "Impact": impact_label,
            "Risk Level": risk_level,
            "Prioritas": combined,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["Prioritas", "Volume", "Avg Risk"], ascending=False).reset_index(drop=True)


def _sb_build_watchlist_tiers(account_summary: pd.DataFrame, edge_rows: pd.DataFrame) -> pd.DataFrame:
    acct = _sb_safe_df(account_summary).copy()
    if acct.empty:
        return pd.DataFrame(columns=["Tier", "Akun", "UID", "Narasi", "Avg Risk", "Priority", "Tindakan"])
    edges = _sb_safe_df(edge_rows)
    max_sim = defaultdict(float)
    if not edges.empty and {"uid_1", "uid_2", "similarity"}.issubset(edges.columns):
        for _, e in edges.iterrows():
            sim = float(e.get("similarity", 0) or 0)
            max_sim[str(e.get("uid_1", ""))] = max(max_sim[str(e.get("uid_1", ""))], sim)
            max_sim[str(e.get("uid_2", ""))] = max(max_sim[str(e.get("uid_2", ""))], sim)
    rows = []
    for _, row in acct.head(15).iterrows():
        avg_risk = float(row.get("avg_risk", 0) or 0)
        prio = int(row.get("priority_posts", 0) or 0)
        total_posts = int(row.get("total_posts", 0) or 0)
        uid = str(row.get("user_id", "-"))
        sim = max_sim.get(uid, 0)
        if avg_risk >= 80 or prio >= 3:
            tier = "TIER 1"
            action = "Immediate Review"
        elif avg_risk >= 70 or total_posts >= 3:
            tier = "TIER 2"
            action = "Sustained Monitoring"
        elif avg_risk >= 50 or sim >= 0.90:
            tier = "TIER 3"
            action = "Network Watch"
        else:
            tier = "OBSERVED"
            action = "Sampling Review"
        rows.append({
            "Tier": tier,
            "Akun": str(row.get("nama", "-")),
            "UID": uid,
            "Narasi": str(row.get("dominant_narrative", "-")),
            "Avg Risk": avg_risk,
            "Priority": prio,
            "Tindakan": action,
        })
    tier_order = {"TIER 1": 0, "TIER 2": 1, "TIER 3": 2, "OBSERVED": 3}
    out = pd.DataFrame(rows)
    return out.sort_values(by=["Tier", "Avg Risk", "Priority"], key=lambda s: s.map(tier_order) if s.name == "Tier" else s, ascending=[True, False, False]).reset_index(drop=True)


def _sb_situation_update(df_all: pd.DataFrame) -> list[list[str]]:
    df_all = _sb_safe_df(df_all)
    if df_all.empty or "post_datetime" not in df_all.columns or df_all["post_datetime"].dropna().empty:
        return [["Data pembanding", "-", "-", "Belum tersedia", "Pembacaan bersifat snapshot periode berjalan"]]
    temp = df_all.dropna(subset=["post_datetime"]).copy().sort_values("post_datetime")
    if len(temp) < 4:
        return [["Data pembanding", "-", "-", "Terbatas", "Jumlah data bertanggal belum memadai untuk perbandingan"]]
    split_time = temp["post_datetime"].min() + (temp["post_datetime"].max() - temp["post_datetime"].min()) / 2
    early = temp[temp["post_datetime"] <= split_time]
    late = temp[temp["post_datetime"] > split_time]
    if late.empty or early.empty:
        return [["Data pembanding", "-", "-", "Terbatas", "Sebaran waktu tidak cukup untuk pemisahan awal-akhir periode"]]
    def _metric_pack(grp):
        top = grp["semantic_label"].value_counts().idxmax() if "semantic_label" in grp.columns and not grp.empty else "-"
        return {
            "Total Post": len(grp),
            "High Risk": _sb_count_high_risk(grp),
            "Prioritas": _sb_count_priority(grp),
            "Anomali": _sb_count_anomaly(grp),
            "Narasi Dominan": top,
        }
    e = _metric_pack(early); l = _metric_pack(late)
    rows = []
    for key in ["Total Post", "High Risk", "Prioritas", "Anomali"]:
        diff = l[key] - e[key]
        trend = f"{diff:+d}"
        meaning = "Naik" if diff > 0 else "Turun" if diff < 0 else "Stabil"
        rows.append([key, str(e[key]), str(l[key]), trend, meaning])
    rows.append(["Narasi Dominan", str(e["Narasi Dominan"]), str(l["Narasi Dominan"]), "Bergeser" if e["Narasi Dominan"] != l["Narasi Dominan"] else "Stabil", "Pantau konsistensi isu"])
    return rows


def _sb_forecast_status(df_all: pd.DataFrame) -> str:
    df_all = _sb_safe_df(df_all)
    if df_all.empty:
        return "Rendah"
    critical = _sb_count_critical(df_all)
    priority = _sb_count_priority(df_all)
    anomaly = _sb_count_anomaly(df_all)
    labels = df_all.get("semantic_label", pd.Series([], dtype=str)).astype(str)
    operational = int(labels.isin(["Ajakan Kekerasan", "Rekrutmen / Baiat", "Glorifikasi Martir", "Demolisi / Pembangkangan"]).sum()) if len(labels) else 0
    if operational > 0 or (critical >= 5 and anomaly >= 5):
        return "Tinggi"
    if priority >= 10 or critical > 0:
        return "Sedang"
    return "Rendah"


def _sb_chart_risk_matrix(risk_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    if risk_df is None or risk_df.empty:
        ax.text(0.5, 0.5, "DATA TIDAK TERSEDIA", color="#dbeafe", ha="center", va="center", transform=ax.transAxes)
    else:
        plot_df = risk_df.head(7).copy()
        xs = plot_df["Volume"].astype(float)
        ys = plot_df["Avg Risk"].astype(float)
        sizes = (plot_df["Priority Count"].astype(float) + 4) * 90
        colors_map = ["#dc2626" if r == "Tinggi" else "#f59e0b" if r == "Sedang" else "#2563eb" for r in plot_df["Risk Level"]]
        ax.scatter(xs, ys, s=sizes, c=colors_map, alpha=0.75, edgecolors="#dbeafe", linewidths=0.9)
        for _, row in plot_df.iterrows():
            ax.annotate(_sb_short(row["Narasi"], 22), (row["Volume"], row["Avg Risk"]), xytext=(6, 4), textcoords="offset points", color="#e5e7eb", fontsize=7)
    ax.set_title("VOLUME EXPOSURE VS RATA-RATA RISIKO", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("Volume Exposure", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("Avg Risk (%)", color="#cbd5e1", fontsize=8)
    ax.grid(True, color="#334155", alpha=0.55, linewidth=0.6)
    ax.tick_params(colors="#cbd5e1", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#475569")
    fig.tight_layout()
    return fig


def _sb_chart_trend(df_src: pd.DataFrame, title="TREN ISU"):
    fig, ax = plt.subplots(figsize=(4.8, 2.65))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    df_src = _sb_safe_df(df_src)
    if "post_datetime" in df_src.columns and df_src["post_datetime"].notna().any():
        temp = df_src.dropna(subset=["post_datetime"]).copy()
        temp["_date"] = temp["post_datetime"].dt.date
        trend = temp.groupby("_date")["post_id"].count().reset_index(name="jumlah")
        ax.plot(trend["_date"].astype(str), trend["jumlah"], color="#2563eb", linewidth=2.2, marker="o", markersize=3)
        ax.tick_params(axis="x", rotation=40)
    else:
        ax.text(0.5, 0.5, "DATA WAKTU TIDAK TERSEDIA", color="#dbeafe", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(True, color="#334155", alpha=0.55, linewidth=0.5)
    ax.tick_params(colors="#cbd5e1", labelsize=6.5)
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_chart_top_accounts(account_summary: pd.DataFrame, title="TOP AKUN PRIORITAS"):
    fig, ax = plt.subplots(figsize=(4.8, 2.65))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    acct = _sb_safe_df(account_summary)
    if not acct.empty and {"nama", "avg_risk"}.issubset(acct.columns):
        temp = acct.head(5).sort_values("avg_risk")
        ax.barh(temp["nama"].astype(str), temp["avg_risk"].astype(float), color="#dc2626")
        ax.set_xlim(0, max(100, float(temp["avg_risk"].max()) + 5))
    else:
        ax.text(0.5, 0.5, "BELUM ADA AKUN PRIORITAS", color="#dbeafe", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color="#334155", alpha=0.55, linewidth=0.5)
    ax.tick_params(colors="#cbd5e1", labelsize=6.4)
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_chart_watchlist(tier_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    if tier_df is None or tier_df.empty:
        ax.text(0.5, 0.5, "WATCHLIST KOSONG", color="#dbeafe", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
    else:
        temp = tier_df.head(8).sort_values("Avg Risk")
        colors_map = ["#dc2626" if t == "TIER 1" else "#f59e0b" if t == "TIER 2" else "#2563eb" for t in temp["Tier"]]
        labels = [f"{_sb_short(a, 18)} | {t}" for a, t in zip(temp["Akun"], temp["Tier"])]
        ax.barh(labels, temp["Avg Risk"].astype(float), color=colors_map)
        ax.set_xlim(0, 100)
    ax.set_title("TARGET MATRIX: WATCHLIST ENTITAS PRIORITAS", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("Avg Risk (%)", color="#cbd5e1", fontsize=8)
    ax.grid(axis="x", color="#334155", alpha=0.55, linewidth=0.5)
    ax.tick_params(colors="#cbd5e1", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_chart_network(edge_rows: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    ax.axis("off")
    edges = _sb_safe_df(edge_rows).head(3)
    ax.set_title("ANALISIS JEJARING: RELASI TERKUAT", color="#f8fafc", fontsize=12, fontweight="bold", pad=8)
    if edges.empty:
        ax.text(0.5, 0.5, "BELUM ADA RELASI KUAT", color="#dbeafe", ha="center", va="center", transform=ax.transAxes)
    else:
        y_positions = [0.78, 0.52, 0.26]
        for y, (_, row) in zip(y_positions, edges.iterrows()):
            left = _sb_short(row.get("akun_1", "-"), 18)
            right = _sb_short(row.get("akun_2", "-"), 18)
            sim = float(row.get("similarity", 0) or 0)
            pairs = int(row.get("pair_count", 0) or 0)
            terms = _sb_short(row.get("shared_terms", "-"), 42)
            ax.plot([0.22, 0.78], [y, y], color="#2563eb", linewidth=4, alpha=0.85, transform=ax.transAxes)
            ax.scatter([0.18, 0.82], [y, y], s=1450, c="#123a5a", edgecolors="#dc2626", linewidths=2, transform=ax.transAxes)
            ax.text(0.18, y, left, color="#dbeafe", ha="center", va="center", fontsize=6.3, transform=ax.transAxes)
            ax.text(0.82, y, right, color="#dbeafe", ha="center", va="center", fontsize=6.3, transform=ax.transAxes)
            ax.text(0.50, y+0.055, f"Similarity: {sim:.2f} | Pairs: {pairs}", color="#f8fafc", ha="center", va="center", fontsize=7, transform=ax.transAxes)
            ax.text(0.50, y-0.065, f"Shared terms: {terms}", color="#93c5fd", ha="center", va="center", fontsize=6.3, transform=ax.transAxes)
    fig.tight_layout()
    return fig


def _sb_chart_activation_curve(status="Sedang"):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    x = np.linspace(-6, 6, 240)
    y = 1 / (1 + np.exp(-x))
    ax.plot(x, y, color="#2563eb", linewidth=3)
    ax.axhline(0.55, linestyle="--", color="#93c5fd", linewidth=1.2, alpha=0.8)
    pts = [(-2.2, 1/(1+np.exp(2.2)), "Phase 1\nJangka Pendek", "#f59e0b"), (0.0, 0.5, "Phase 2\nTitik Kritis", "#dc2626"), (2.3, 1/(1+np.exp(-2.3)), "Phase 3\nFase Operasional", "#991b1b")]
    for px, py, label, col in pts:
        ax.scatter([px], [py], s=90, c=col, edgecolors="#dbeafe", linewidths=0.8, zorder=5)
        ax.text(px+0.15, py+0.08, label, color="#f8fafc", fontsize=7, bbox=dict(facecolor="#0b1220", edgecolor=col, alpha=0.85, pad=4))
    ax.text(-5.8, 0.58, "ESCALATION THRESHOLD", color="#93c5fd", fontsize=7, fontweight="bold")
    ax.text(0.02, 0.03, f"Skenario paling mungkin saat ini: {status}", color="#f8fafc", fontsize=8, transform=ax.transAxes)
    ax.set_title("FORECASTING ANCAMAN ESKALASI", color="#f8fafc", fontsize=12, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(True, color="#334155", alpha=0.45, linewidth=0.5)
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_cover_story(dataset_name: str, period_label: str, styles):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, Spacer, Table, TableStyle
    story = [Spacer(1, 0.9*cm)]
    if os.path.exists(LOGO_PATH):
        try:
            img = Image(LOGO_PATH)
            img.drawHeight = 2.2*cm
            img.drawWidth = 2.2*cm
            img.hAlign = "CENTER"
            story += [img, Spacer(1, 0.35*cm)]
        except Exception:
            pass
    else:
        story += [_sb_card("BIN", ["LOGO_PATH belum ditemukan: bin.png"], 110, styles, border="#f59e0b", background="#111827"), Spacer(1, 0.25*cm)]
    story += [Paragraph("KLASIFIKASI: PRODUK STRATEGIS | PAPARAN PIMPINAN", styles["SBTerminalMini"]), Spacer(1, 0.35*cm)]
    story += [Paragraph("INTEL BRIEF: ANALISIS\nNARASI RADIKAL DIGITAL", styles["SBCoverTitle"])]
    story += [Paragraph("Hasil Analisis Narasi Radikal Digital Berbasis Sistem Analitik dan Momentum Isu", styles["SBCoverSub"]), Spacer(1, 0.55*cm)]
    meta = _sb_card("PROFIL ANALISIS", [
        f"Dataset : {_sb_short(dataset_name, 80)}",
        f"Periode : {period_label}",
        "Sumber  : Unggahan Operator / Dashboard",
    ], 310, styles, border="#334155", background="#0b1220", body_style="SBTerminalMini")
    meta.hAlign = "CENTER"
    story += [meta, Spacer(1, 2.0*cm)]
    footer = _sb_card("IDENTITAS PRODUK", [
        "BADAN INTELIJEN NEGARA",
        datetime.now().strftime("Jakarta, %d %B %Y"),
    ], 420, styles, border="#1d4ed8", background="#0b1220", body_style="SBCardBodySmall")
    footer.hAlign = "CENTER"
    story += [footer, PageBreak()]
    return story


def _sb_executive_story(intel: dict, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    df_all = _sb_safe_df(df_all)
    acct = _sb_safe_df(account_summary)
    total_entities = int(df_all["entity_id"].nunique()) if "entity_id" in df_all.columns and not df_all.empty else int(df_all["user_id"].nunique()) if "user_id" in df_all.columns and not df_all.empty else 0
    story = [_sb_page_title("Executive Warning & Decision Brief", f"{intel.get('warning','-')} | Confidence: {_sb_confidence_level(df_all, edge_rows)}", styles), Spacer(1, 10)]
    kpi = Table([[
        _sb_kpi("01 | Baris Dianalisis", f"{len(df_all):,}", "total post", 126, styles, "#2563eb"),
        _sb_kpi("02 | Entitas Terlacak", f"{total_entities:,}", "akun / entitas", 126, styles, "#2563eb"),
        _sb_kpi("03 | Konten Prioritas", f"{_sb_count_priority(df_all):,}", "priority queue", 126, styles, "#f59e0b"),
        _sb_kpi("04 | High Risk Posting", f"{_sb_count_critical(df_all):,}", "critical risk", 126, styles, "#dc2626"),
    ]], colWidths=[134,134,134,134])
    kpi.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]))
    story += [kpi, Spacer(1, 13)]
    warning = _sb_card("WARNING UTAMA", [
        intel.get("judgement", intel.get("warning", "-")),
        f"SO WHAT: Isu dominan {_sb_top_narrative(df_all)} berpotensi menjadi pintu masuk konsolidasi solidaritas, delegitimasi, dan pembingkaian ideologis alternatif.",
        f"CONFIDENCE: {_sb_confidence_level(df_all, edge_rows)} berdasarkan volume data, skor hybrid, konsistensi akun, dan relasi jaringan.",
    ], 250, styles, border="#f59e0b", background="#1a1710")
    watch = []
    if not acct.empty:
        for _, row in acct.head(4).iterrows():
            watch.append(f"{row.get('nama','-')} | {row.get('dominant_narrative','-')} | Risk {_sb_pct(row.get('avg_risk',0))}")
    else:
        watch = ["Belum ada watchlist akun menonjol."]
    watch_card = _sb_card("TITIK PERHATIAN PIMPINAN", watch, 250, styles, border="#1d4ed8", background="#0b1220")
    two = Table([[warning, watch_card]], colWidths=[266,266])
    two.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [two, Spacer(1, 10)]
    decision = _sb_card("DECISION NEEDED", _sb_decision_needed(df_all, acct), 540, styles, border="#dc2626", background="#120d12")
    story += [decision, PageBreak()]
    return story


def _sb_5w1h_story(intel: dict, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    five = intel.get("fivew1h", {})
    story = [_sb_page_title("Strategic Situation 5W + 1H", "Kerangka ringkas untuk membaca ancaman utama, aktor, vektor, waktu, motif, dan metode penyebaran.", styles), Spacer(1, 12)]
    items = [
        ("WHAT | Ancaman Utama", five.get("What", "-")),
        ("WHO | Aktor Kunci", five.get("Who", "-")),
        ("WHERE | Vektor", five.get("Where", "-")),
        ("WHEN | Jendela Waktu", five.get("When", "-")),
        ("WHY | Motif", five.get("Why", "-")),
        ("HOW | Metode", five.get("How", "-")),
    ]
    rows = []
    for i in range(0, 6, 2):
        rows.append([_sb_card(items[i][0], [items[i][1]], 252, styles), _sb_card(items[i+1][0], [items[i+1][1]], 252, styles)])
    tbl = Table(rows, colWidths=[266,266], rowHeights=[110,110,130])
    tbl.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),9),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [tbl, PageBreak()]
    return story


def _sb_takeaways_story(intel: dict, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    df_all = _sb_safe_df(df_all)
    story = [_sb_page_title("Key Takeaways & Situation Update", "Halaman cepat untuk memahami what happened, so what, dan now what.", styles), Spacer(1, 10)]
    top = _sb_top_narrative(df_all)
    so = _sb_card("WHAT / SO WHAT / NOW WHAT", [
        f"WHAT  : {top} menjadi isu utama pada periode {period_label}.",
        "SO WHAT: Isu ini dapat menghubungkan emosi solidaritas, delegitimasi sistem, dan penguatan identitas ideologis.",
        "NOW WHAT: Prioritaskan review manual, monitoring akun Tier 1, dan kontra-narasi berbasis isu dominan.",
    ], 540, styles, border="#f59e0b", background="#17120b")
    story += [so, Spacer(1, 8)]
    take = _sb_card("5 PESAN STRATEGIS UNTUK PIMPINAN", [f"{idx+1}. {line}" for idx, line in enumerate(_sb_key_takeaways(df_all, account_summary, edge_rows, period_label))], 540, styles, border="#1d4ed8")
    story += [take, Spacer(1, 8)]
    rows = _sb_situation_update(df_all)
    story += [_sb_card("SITUATION UPDATE: WHAT CHANGED", ["Jika belum ada baseline periode sebelumnya, sistem membandingkan awal vs akhir periode berjalan."], 540, styles, body_style="SBCardBodySmall"), Spacer(1, 5)]
    story += [_sb_table(["Indikator", "Awal", "Akhir", "Perubahan", "Makna Intelijen"], rows, [100,70,70,80,220], styles), PageBreak()]
    return story


def _sb_risk_matrix_story(df_all: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer
    risk_df = _sb_build_risk_matrix(df_all)
    story = [_sb_page_title("Analisa Narasi: Volume Exposure vs Rata-Rata Risiko", "Strategic risk matrix untuk membedakan isu yang ramai, berisiko, atau keduanya.", styles), Spacer(1, 10)]
    story += [_sb_fig_to_image(_sb_chart_risk_matrix(risk_df), 17.3, 10.5), Spacer(1, 6)]
    rows = []
    if not risk_df.empty:
        for _, row in risk_df.head(5).iterrows():
            rows.append([_sb_short(row["Narasi"], 28), str(int(row["Volume"])), _sb_pct(row["Avg Risk"]), row["Likelihood"], row["Impact"], row["Risk Level"]])
    else:
        rows = [["-", "-", "-", "-", "-", "-"]]
    story += [_sb_table(["Narasi", "Vol", "Avg Risk", "Likelihood", "Impact", "Level"], rows, [160,45,65,85,85,95], styles), Spacer(1, 8)]
    conclusion = "Kesimpulan: isu dengan volume tinggi belum tentu paling mematikan; isu dengan risiko rata-rata tinggi dan prioritas banyak perlu ditempatkan sebagai watch escalation."
    story += [_sb_card("KESIMPULAN ANALITIS", [conclusion], 540, styles, border="#2563eb", background="#0b1220"), PageBreak()]
    return story


def _sb_issue_story(section: dict, period_label: str, idx: int, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    issue_name = section.get("issue_name", "Narasi")
    issue_df = _sb_safe_df(section.get("issue_df"))
    issue_accounts = _sb_safe_df(section.get("issue_accounts"))
    issue_edges = _sb_safe_df(section.get("issue_edges"))
    assess = section.get("assessment") or _brief_compose_issue_assessment(issue_name, issue_df, issue_accounts, issue_edges)
    avg_risk = float(pd.to_numeric(issue_df.get("final_risk_score", 0), errors="coerce").fillna(0).mean()) if not issue_df.empty and "final_risk_score" in issue_df.columns else 0.0
    entity_col = "entity_id" if "entity_id" in issue_df.columns else "user_id"
    ent_count = int(issue_df[entity_col].nunique()) if not issue_df.empty and entity_col in issue_df.columns else 0
    priority = _sb_count_priority(issue_df)
    title_prefix = "ANCAMAN PRIORITAS" if idx <= 3 else "NARASI PRIORITAS"
    story = [_sb_page_title(f"{title_prefix} {idx}: {issue_name}", f"Snapshot periode {period_label}", styles), Spacer(1, 10)]
    metric_tbl = Table([[
        _sb_kpi("Volume", str(len(issue_df)), "post", 82, styles, "#2563eb"),
        _sb_kpi("Entitas", str(ent_count), "akun", 82, styles, "#2563eb"),
        _sb_kpi("Prioritas", str(priority), "queue", 82, styles, "#f59e0b"),
        _sb_kpi("Avg Risk", _sb_pct(avg_risk), "rata-rata", 82, styles, "#dc2626"),
    ]], colWidths=[90,90,90,90])
    metric_tbl.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]))
    left = Table([[metric_tbl], [_sb_card("JUDGEMENT INTELIJEN", [assess.get("judgement", "-")], 250, styles, border="#1d4ed8")], [_sb_card("AKUN DOMINAN & EARLY WARNING", [assess.get("top_account", "-")] + assess.get("early_warning", [])[:2], 250, styles, border="#1d4ed8")]], colWidths=[260])
    left.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"TOP")]))
    right = Table([[_sb_fig_to_image(_sb_chart_trend(issue_df, "TREN ISU"), 8.2, 4.3)], [_sb_fig_to_image(_sb_chart_top_accounts(issue_accounts if not issue_accounts.empty else summarize_entities_from_posts(issue_df), "TOP AKUN PRIORITAS"), 8.2, 4.3)]], colWidths=[260])
    right.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"TOP")]))
    grid = Table([[left, right]], colWidths=[270,270])
    grid.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [grid, Spacer(1, 4)]
    story += [_sb_card("FORECASTING & PROBLEM SOLVING", [assess.get("forecast", "-"), assess.get("problem_solving", "-")], 540, styles, border="#dc2626", background="#120d12"), PageBreak()]
    return story


def _sb_watchlist_story(account_summary: pd.DataFrame, edge_rows: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer
    tier_df = _sb_build_watchlist_tiers(account_summary, edge_rows)
    story = [_sb_page_title("Target Matrix: Watchlist Entitas Prioritas", "Akun diseleksi berdasarkan avg risk, priority post, konsistensi narasi, dan kedekatan jaringan.", styles), Spacer(1, 10)]
    story += [_sb_fig_to_image(_sb_chart_watchlist(tier_df), 17.3, 9.7), Spacer(1, 8)]
    rows = []
    if not tier_df.empty:
        for _, row in tier_df.head(8).iterrows():
            rows.append([row["Tier"], _sb_short(row["UID"], 14), _sb_short(row["Akun"], 18), _sb_short(row["Narasi"], 24), _sb_pct(row["Avg Risk"]), str(int(row["Priority"])), row["Tindakan"]])
    else:
        rows = [["-", "-", "-", "-", "-", "-", "-"]]
    story += [_sb_table(["Tier", "UID", "Akun", "Narasi", "Risk", "Prio", "Tindakan"], rows, [52,72,90,135,52,42,97], styles), PageBreak()]
    return story


def _sb_network_story(edge_rows: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer
    edges = _sb_safe_df(edge_rows)
    story = [_sb_page_title("Analisis Jejaring: Relasi Terkuat", "Membaca kedekatan semantik, pasangan akun, dan potensi penguatan resonansi narasi.", styles), Spacer(1, 10)]
    # Tinggi grafik dikurangi agar kartu insight tidak terdorong ke halaman kosong berikutnya.
    story += [_sb_fig_to_image(_sb_chart_network(edges), 17.3, 7.8), Spacer(1, 5)]
    insight = "Kedekatan semantik yang tinggi dapat mengindikasikan pola replikasi narasi, penggunaan template pesan, atau amplifikasi oleh akun yang memiliki resonansi serupa. Hasil ini tetap perlu divalidasi manual terhadap konteks konten."
    if not edges.empty:
        e = edges.iloc[0]
        insight = f"Relasi terkuat saat ini berada pada {e.get('akun_1','-')} - {e.get('akun_2','-')} dengan similarity {float(e.get('similarity',0)):.2f}. {insight}"
    story += [_sb_card("NETWORK READING", [insight], 540, styles, border="#1d4ed8"), PageBreak()]
    return story


def _sb_forecasting_story(df_all: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    status = _sb_forecast_status(df_all)
    story = [_sb_page_title("Forecasting Ancaman Eskalasi", "Skenario rendah, sedang, dan tinggi untuk menentukan ambang perhatian berikutnya.", styles), Spacer(1, 10)]
    story += [_sb_fig_to_image(_sb_chart_activation_curve(status), 17.3, 10.5), Spacer(1, 8)]
    rows = [
        ["Rendah", "Narasi tetap berupa opini/solidaritas umum", "Tidak ada ajakan, engagement stabil", "Monitoring rutin"],
        ["Sedang", "Narasi terkonsolidasi pada akun tertentu", "Akun berulang, similarity naik, anomali engagement", "Review manual dan watchlist"],
        ["Tinggi", "Narasi bergeser ke ajakan/rekrutmen/glorifikasi", "Diksi kewajiban, panggilan aksi, migrasi kanal", "Eskalasi monitoring dan kontra-narasi"],
    ]
    story += [_sb_table(["Skenario", "Kondisi", "Indikator Pemicu", "Respons"], rows, [65,155,180,140], styles), PageBreak()]
    return story


def _sb_action_evidence_story(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    critical = _sb_count_critical(df_all)
    recommendations = build_strategic_recommendations(_sb_safe_df(df_all), _sb_safe_df(account_summary), _sb_safe_df(edge_rows))
    story = [_sb_page_title("Rencana Tindak Lanjut Operasional", "Aksi bertahap untuk pimpinan dan operator: validasi, monitoring, kontra-narasi, serta pendalaman.", styles), Spacer(1, 10)]
    cards = Table([[
        _sb_card("01. REVIEW & VALIDASI (24 JAM)", [f"Bentuk antrean review prioritas untuk {critical} posting berisiko kritis.", "Gunakan watchlist Tier 1 untuk manuver review cepat.", "False positive control dibaca bersama indikator kuat."], 168, styles, border="#1d4ed8"),
        _sb_card("02. MONITORING LANJUTAN", ["Identifikasi pola ajakan, glorifikasi, dan migrasi kanal tertutup.", "Pantau pergeseran dari delegitimasi menuju rekrutmen aktif.", "Dalami relasi dengan similarity tertinggi."], 168, styles, border="#1d4ed8"),
        _sb_card("03. KONTRA-NARASI STRATEGIS", ["Susun respons tematik sesuai isu dominan.", "Pisahkan evidensi per akun dan per narasi.", "Gunakan bahan biltus yang tajam dan tepat sasaran."], 168, styles, border="#1d4ed8"),
    ]], colWidths=[180,180,180])
    cards.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [cards, Spacer(1, 8)]
    story += [_sb_card("REKOMENDASI STRATEGIS SISTEM", recommendations[:3], 540, styles, border="#f59e0b", background="#17120b"), PageBreak()]
    return story


def _sb_evidence_story(df_all: pd.DataFrame, styles):
    from reportlab.platypus import PageBreak, Spacer
    df_all = _sb_safe_df(df_all)
    story = [_sb_page_title("Terminal Logs: Evidensi Prioritas", "Konten prioritas diberi kode EV untuk memudahkan rujukan silang dan verifikasi cepat.", styles), Spacer(1, 10)]
    if df_all.empty:
        story += [_sb_card("EVIDENCE LOG", ["Belum ada evidensi prioritas."], 540, styles), PageBreak()]
        return story
    sort_cols = [c for c in ["priority_score", "final_risk_score", "total_engagement"] if c in df_all.columns]
    top_posts = df_all.sort_values(sort_cols, ascending=False).head(5) if sort_cols else df_all.head(5)
    for idx, (_, row) in enumerate(top_posts.iterrows(), start=1):
        ev_code = f"EV-{idx:02d}"
        risk = float(row.get("final_risk_score", 0) or 0)
        status = "High Risk (CRITICAL)" if risk >= 80 else "High Risk" if risk >= 65 else "Priority"
        title = f"{ev_code} | {row.get('nama','-')} | Risk {risk:.1f}% | {status}"
        excerpt = "> [...] " + _sb_short(row.get("isi_postingan", "-"), 190)
        tag = f"System Tag: {_sb_short(row.get('alasan_deteksi','-'), 130)} | Narasi: {_sb_short(row.get('semantic_label','-'), 45)}"
        story += [_sb_card(title, [excerpt, tag], 540, styles, border="#1d4ed8", background="#0b1220"), Spacer(1, 6)]
    story += [PageBreak()]
    return story




def _sb_chart_momentum_bar(momentum_insight: Dict[str, object]):
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    mc = momentum_insight.get("momentum_counts", pd.DataFrame()) if isinstance(momentum_insight, dict) else pd.DataFrame()
    if mc is None or mc.empty:
        ax.text(0.5, 0.5, "DATA MOMENTUM TIDAK TERSEDIA", color="#dbeafe", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    else:
        top = mc.head(7).copy().sort_values("jumlah_post")
        colors_map = ["#dc2626" if float(r.get("avg_risk", 0) or 0) >= 65 else "#f59e0b" if float(r.get("avg_risk", 0) or 0) >= 45 else "#2563eb" for _, r in top.iterrows()]
        ax.barh(top["momentum"].astype(str).apply(lambda x: _sb_short(x, 24)), top["jumlah_post"].astype(float), color=colors_map)
        ax.set_xlabel("Jumlah Post", color="#cbd5e1", fontsize=8)
    ax.set_title("MOMENTUM DOMINAN: VOLUME EXPOSURE", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.grid(axis="x", color="#334155", alpha=0.55, linewidth=0.5)
    ax.tick_params(colors="#cbd5e1", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_chart_momentum_narrative_heatmap(momentum_insight: Dict[str, object]):
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    fig.patch.set_facecolor("#070b10")
    ax.set_facecolor("#0b1220")
    heat = momentum_insight.get("momentum_narrative", pd.DataFrame()) if isinstance(momentum_insight, dict) else pd.DataFrame()
    if heat is None or heat.empty:
        ax.text(0.5, 0.5, "HEATMAP MOMENTUM-NARASI BELUM TERSEDIA", color="#dbeafe", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    else:
        temp = heat.copy()
        if len(temp) > 8:
            temp = temp.iloc[:8]
        if temp.shape[1] > 7:
            temp = temp[temp.sum(axis=0).sort_values(ascending=False).head(7).index]
        arr = temp.values.astype(float)
        ax.imshow(arr, aspect="auto", cmap="Reds")
        ax.set_xticks(range(len(temp.columns)))
        ax.set_xticklabels([_sb_short(c, 14) for c in temp.columns], rotation=35, ha="right", color="#cbd5e1", fontsize=6.2)
        ax.set_yticks(range(len(temp.index)))
        ax.set_yticklabels([_sb_short(i, 22) for i in temp.index], color="#cbd5e1", fontsize=6.2)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if arr[i, j] > 0:
                    ax.text(j, i, str(int(arr[i, j])), ha="center", va="center", color="#f8fafc", fontsize=5.8)
    ax.set_title("HEATMAP MOMENTUM VS NARASI", color="#f8fafc", fontsize=10.5, fontweight="bold")
    for s in ax.spines.values():
        s.set_color("#1d4ed8")
    fig.tight_layout()
    return fig


def _sb_momentum_first_story(df_all: pd.DataFrame, period_label: str, styles):
    from reportlab.platypus import PageBreak, Spacer, Table, TableStyle
    df_all = _sb_safe_df(df_all)
    momentum_insight = build_momentum_insight(df_all)
    dom = momentum_insight.get("dominant_momentum", "Belum terdefinisi")
    dtype = momentum_insight.get("dominant_type", "Belum terdefinisi")
    mc = momentum_insight.get("momentum_counts", pd.DataFrame())
    if not df_all.empty and "momentum" in df_all.columns:
        dom_subset = df_all[df_all["momentum"].astype(str) == str(dom)].copy()
    else:
        dom_subset = pd.DataFrame()
    dom_posts = len(dom_subset) if not dom_subset.empty else 0
    if not dom_subset.empty and "entity_id" in dom_subset.columns:
        dom_entities = int(dom_subset["entity_id"].nunique())
    elif not dom_subset.empty and "user_id" in dom_subset.columns:
        dom_entities = int(dom_subset["user_id"].nunique())
    else:
        dom_entities = 0
    dom_priority = _sb_count_priority(dom_subset) if not dom_subset.empty else 0
    dom_high = _sb_count_high_risk(dom_subset) if not dom_subset.empty else 0
    avg_risk = float(pd.to_numeric(dom_subset.get("final_risk_score", pd.Series(dtype=float)), errors="coerce").fillna(0).mean()) if not dom_subset.empty and "final_risk_score" in dom_subset.columns else 0.0

    story = [_sb_page_title("Eksploitasi Momentum: Momentum-First Intelligence Layer", f"Pembacaan momentum berdiri sendiri untuk periode {period_label}", styles), Spacer(1, 10)]
    kpi = Table([[
        _sb_kpi("Momentum Dominan", _sb_short(dom, 18), dtype, 126, styles, "#f59e0b"),
        _sb_kpi("Volume Momentum", f"{dom_posts:,}", "post pada momentum dominan", 126, styles, "#2563eb"),
        _sb_kpi("Entitas", f"{dom_entities:,}", "aktor pada momentum", 126, styles, "#2563eb"),
        _sb_kpi("Avg Risk", _sb_pct(avg_risk), f"High risk: {dom_high} | Priority: {dom_priority}", 126, styles, "#dc2626"),
    ]], colWidths=[134,134,134,134])
    kpi.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [kpi, Spacer(1, 9)]

    left_lines = build_momentum_intel_brief_lines(df_all, momentum_insight)
    left_lines = left_lines[:4] + ["Insight: momentum-first dipakai agar laporan tidak hanya narasi-first, tetapi juga membaca momentum yang sedang dieksploitasi, aktor yang menumpang, dan narasi yang menempel pada momen tersebut."]
    left = _sb_card("MOMENTUM LENS / MAKNA STRATEGIS", left_lines, 255, styles, border="#f59e0b", background="#17120b")
    dom_narr = momentum_insight.get("dominant_narratives", []) or ["Belum ada narasi dominan pada momentum aktif."]
    dom_acc = momentum_insight.get("dominant_accounts", []) or ["Belum ada aktor dominan pada momentum aktif."]
    right = _sb_card("NARASI & AKTOR PADA MOMENTUM DOMINAN", ["Narasi: " + ", ".join(dom_narr[:3]), "Aktor: " + ", ".join(dom_acc[:3])], 255, styles, border="#1d4ed8", background="#0b1220")
    top = Table([[left, right]], colWidths=[270,270])
    top.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [top, Spacer(1, 8)]

    charts = Table([[
        _sb_fig_to_image(_sb_chart_momentum_bar(momentum_insight), 8.45, 4.25),
        _sb_fig_to_image(_sb_chart_momentum_narrative_heatmap(momentum_insight), 8.45, 4.25),
    ]], colWidths=[270,270])
    charts.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]))
    story += [charts, Spacer(1, 8)]

    rows = []
    if mc is not None and not mc.empty:
        for _, row in mc.head(6).iterrows():
            rows.append([
                _sb_short(row.get("momentum", "-"), 24),
                _sb_short(row.get("jenis_momentum", "-"), 18),
                str(int(row.get("jumlah_post", 0) or 0)),
                str(int(row.get("entitas", 0) or 0)),
                str(int(row.get("high_risk", 0) or 0)),
                str(int(row.get("prioritas", 0) or 0)),
                _sb_pct(row.get("avg_risk", 0)),
            ])
    else:
        rows = [["-", "-", "-", "-", "-", "-", "-"]]
    # Insight momentum sudah diintegrasikan ke kartu MOMENTUM LENS agar tidak menjadi halaman kosong.
    story += [_sb_table(["Momentum", "Jenis", "Post", "Entitas", "High", "Prio", "Avg Risk"], rows, [145,105,45,50,45,45,65], styles), PageBreak()]
    return story

def _create_intelligence_brief_pdf_report_reportlab(dataset_name: str, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate
    buffer = io.BytesIO()
    styles = _sb_styles()
    df_all = _sb_safe_df(df_all)
    account_summary = _sb_safe_df(account_summary)
    edge_rows = _sb_safe_df(edge_rows)
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=3)
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=0.95*cm, rightMargin=0.95*cm, topMargin=0.75*cm, bottomMargin=0.75*cm)
    story = []
    story += _sb_cover_story(dataset_name, period_label, styles)
    story += _sb_executive_story(intel, df_all, account_summary, edge_rows, period_label, styles)
    story += _sb_momentum_first_story(df_all, period_label, styles)
    story += _sb_takeaways_story(intel, df_all, account_summary, edge_rows, period_label, styles)
    story += _sb_5w1h_story(intel, styles)
    story += _sb_risk_matrix_story(df_all, styles)
    for idx, section in enumerate(issue_sections, start=1):
        story += _sb_issue_story(section, period_label, idx, styles)
    story += _sb_watchlist_story(account_summary, edge_rows, styles)
    story += _sb_network_story(edge_rows, styles)
    story += _sb_forecasting_story(df_all, styles)
    story += _sb_action_evidence_story(df_all, account_summary, edge_rows, styles)
    story += _sb_evidence_story(df_all, styles)
    doc.build(story, onFirstPage=lambda c, d: _sb_canvas_background(c, d, cover=True), onLaterPages=lambda c, d: _sb_canvas_background(c, d, cover=False))
    buffer.seek(0)
    return buffer.getvalue()


def create_intelligence_brief_pdf_report(dataset_name: str, df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, period_label: str) -> bytes:
    """Generate Strategic Cyber Intelligence style PDF for Executive Summary mode."""
    if HAS_REPORTLAB:
        try:
            return _create_intelligence_brief_pdf_report_reportlab(dataset_name, df_all, account_summary, edge_rows, period_label)
        except Exception as exc:
            # Tampilkan error di Streamlit agar debugging tidak diam-diam jatuh ke desain lama.
            try:
                st.warning(f"Gagal membuat Strategic Intelligence Brief, memakai fallback PDF lama. Detail: {exc}")
            except Exception:
                pass
    buffer = io.BytesIO()
    intel = build_intelligence_assessment(_sb_safe_df(df_all), _sb_safe_df(account_summary), _sb_safe_df(edge_rows), period_label)
    issue_sections = build_issue_brief_sections(_sb_safe_df(df_all), _sb_safe_df(account_summary), _sb_safe_df(edge_rows), period_label, max_issues=3)
    top_posts = _sb_safe_df(df_all).sort_values([c for c in ["priority_score", "final_risk_score", "total_engagement"] if c in _sb_safe_df(df_all).columns], ascending=False).head(5).copy() if df_all is not None and not _sb_safe_df(df_all).empty else pd.DataFrame()
    with PdfPages(buffer) as pdf:
        _pdf_save_fig(pdf, _pdf_make_brief_cover_page(dataset_name, period_label))
        _pdf_save_fig(pdf, _pdf_make_warning_summary_page(intel, _sb_safe_df(df_all), _sb_safe_df(account_summary), period_label))
        try:
            _pdf_save_fig(pdf, _pdf_make_momentum_summary_page(build_momentum_insight(_sb_safe_df(df_all)), period_label))
        except Exception:
            pass
        _pdf_save_fig(pdf, _pdf_make_5w1h_cards_page(intel.get("fivew1h", {})))
        for idx, section in enumerate(issue_sections, start=1):
            _pdf_save_fig(pdf, _pdf_make_issue_story_page(section, period_label, idx))
        _pdf_save_fig(pdf, _pdf_make_network_priority_page(_sb_safe_df(account_summary), _sb_safe_df(edge_rows), period_label))
        _pdf_save_fig(pdf, _pdf_make_content_watchlist_page(top_posts))
    buffer.seek(0)
    return buffer.getvalue()



def _sb_prepare_trend_data(df_src: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df_src = _sb_safe_df(df_src)
    if df_src.empty or 'post_datetime' not in df_src.columns or not df_src['post_datetime'].notna().any():
        return pd.DataFrame(columns=['bucket', 'label', 'jumlah']), 'harian'

    temp = df_src.dropna(subset=['post_datetime']).copy().sort_values('post_datetime')
    if temp.empty:
        return pd.DataFrame(columns=['bucket', 'label', 'jumlah']), 'harian'

    span_days = max(int((temp['post_datetime'].max() - temp['post_datetime'].min()).days), 0)
    if span_days <= 45:
        granularity = 'harian'
        temp['_bucket'] = temp['post_datetime'].dt.floor('D')
        label_func = lambda s: s.dt.strftime('%d %b')
    elif span_days <= 180:
        granularity = 'mingguan'
        temp['_bucket'] = temp['post_datetime'].dt.to_period('W-MON').apply(lambda p: p.start_time)
        label_func = lambda s: s.dt.strftime('%d %b')
    else:
        granularity = 'bulanan'
        temp['_bucket'] = temp['post_datetime'].dt.to_period('M').dt.to_timestamp()
        label_func = lambda s: s.dt.strftime('%b %Y')

    trend = temp.groupby('_bucket')['post_id'].count().reset_index(name='jumlah').rename(columns={'_bucket': 'bucket'})
    trend['label'] = label_func(pd.to_datetime(trend['bucket']))
    return trend, granularity


def _sb_chart_trend(df_src: pd.DataFrame, title="TREN ISU"):
    fig, ax = plt.subplots(figsize=(4.8, 2.75))
    fig.patch.set_facecolor('#070b10')
    ax.set_facecolor('#0b1220')
    trend, granularity = _sb_prepare_trend_data(df_src)

    if trend.empty:
        ax.text(0.5, 0.5, 'DATA WAKTU TIDAK TERSEDIA', color='#dbeafe', ha='center', va='center', transform=ax.transAxes, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        x = np.arange(len(trend))
        marker_size = 3 if len(trend) <= 16 else 2
        ax.plot(x, trend['jumlah'].astype(float), color='#2563eb', linewidth=2.2, marker='o', markersize=marker_size)
        max_ticks = 10 if granularity == 'bulanan' else 8
        if len(trend) <= max_ticks:
            tick_idx = x
        else:
            tick_idx = np.linspace(0, len(trend) - 1, num=max_ticks, dtype=int)
            tick_idx = np.unique(tick_idx)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(trend.iloc[tick_idx]['label'].tolist(), rotation=35, ha='right')
        ax.set_xlabel(f'Agregasi {granularity}', color='#cbd5e1', fontsize=7.5)
        ax.margins(x=0.02)

    ax.set_title(title, color='#f8fafc', fontsize=10, fontweight='bold')
    ax.grid(True, color='#334155', alpha=0.45, linewidth=0.5)
    ax.tick_params(colors='#cbd5e1', labelsize=6.3)
    for s in ax.spines.values():
        s.set_color('#1d4ed8')
    fig.tight_layout()
    return fig


def _sb_paginated_table_story(title: str, subtitle: str, headers: list[str], rows: list[list[str]], widths: list[float], styles, rows_per_page: int = 18):
    from reportlab.platypus import Spacer, PageBreak
    story = []
    if not rows:
        rows = [['-' for _ in headers]]
    chunks = [rows[i:i + rows_per_page] for i in range(0, len(rows), rows_per_page)]
    for idx, chunk in enumerate(chunks, start=1):
        page_title = title if len(chunks) == 1 else f"{title} ({idx}/{len(chunks)})"
        story += [_sb_page_title(page_title, subtitle, styles), Spacer(1, 10)]
        story += [_sb_table(headers, chunk, widths, styles), PageBreak()]
    return story


def _sb_appendix_tables_story(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, styles):
    df_all = _sb_safe_df(df_all)
    account_summary = _sb_safe_df(account_summary)
    edge_rows = _sb_safe_df(edge_rows)
    story = []

    priority_rows = []
    if not df_all.empty:
        sort_cols = [c for c in ['priority_score', 'final_risk_score', 'total_engagement'] if c in df_all.columns]
        temp = df_all.sort_values(sort_cols, ascending=False).head(30) if sort_cols else df_all.head(30)
        for _, row in temp.iterrows():
            priority_rows.append([
                str(row.get('nama', '-'))[:18],
                str(row.get('user_id', '-'))[:12],
                str(row.get('semantic_label', '-'))[:22],
                _sb_pct(row.get('final_risk_score', 0)),
                _sb_pct(row.get('priority_score', 0)),
                str(int(row.get('total_engagement', 0) or 0)),
            ])
    story += _sb_paginated_table_story(
        'Lampiran Tabel: Konten Prioritas',
        'Daftar ringkas posting dengan skor prioritas tertinggi untuk pendalaman lebih lanjut.',
        ['Akun', 'UID', 'Narasi', 'Risk', 'Priority', 'Engage'],
        priority_rows,
        [120, 80, 145, 55, 60, 70],
        styles,
        rows_per_page=16,
    )

    account_rows = []
    if not account_summary.empty:
        temp = account_summary.sort_values([c for c in ['avg_risk', 'priority_posts', 'high_risk_posts'] if c in account_summary.columns], ascending=False).head(30)
        for _, row in temp.iterrows():
            account_rows.append([
                str(row.get('nama', '-'))[:22],
                str(row.get('user_id', '-'))[:12],
                str(row.get('dominant_narrative', '-'))[:24],
                _sb_pct(row.get('avg_risk', 0)),
                str(int(row.get('priority_posts', 0) or 0)),
                str(int(row.get('high_risk_posts', 0) or 0)),
            ])
    story += _sb_paginated_table_story(
        'Lampiran Tabel: Ringkasan Akun',
        'Ringkasan entitas dengan rata-rata risiko, post prioritas, dan post high risk tertinggi.',
        ['Akun', 'UID/Entitas', 'Narasi Dominan', 'Avg Risk', 'Prio', 'High'],
        account_rows,
        [125, 85, 150, 55, 45, 45],
        styles,
        rows_per_page=16,
    )

    edge_rows_out = []
    if not edge_rows.empty:
        temp = edge_rows.sort_values([c for c in ['similarity', 'pair_count'] if c in edge_rows.columns], ascending=False).head(30)
        for _, row in temp.iterrows():
            edge_rows_out.append([
                str(row.get('akun_1', '-'))[:18],
                str(row.get('akun_2', '-'))[:18],
                f"{float(row.get('similarity', 0) or 0):.2f}",
                str(int(row.get('pair_count', 0) or 0)),
                str(row.get('shared_terms', '-'))[:26],
            ])
    story += _sb_paginated_table_story(
        'Lampiran Tabel: Relasi Jejaring',
        'Pasangan akun dengan kemiripan semantik tertinggi untuk mendukung pembacaan jaringan.',
        ['Akun 1', 'Akun 2', 'Similarity', 'Pairs', 'Shared Terms'],
        edge_rows_out,
        [110, 110, 70, 50, 170],
        styles,
        rows_per_page=18,
    )
    return story


def _create_full_intelligence_pdf_report_reportlab(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    period_label: str,
) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate

    buffer = io.BytesIO()
    styles = _sb_styles()
    df_all = _sb_safe_df(df_all)
    account_summary = _sb_safe_df(account_summary)
    edge_rows = _sb_safe_df(edge_rows)
    intel = build_intelligence_assessment(df_all, account_summary, edge_rows, period_label)
    issue_sections = build_issue_brief_sections(df_all, account_summary, edge_rows, period_label, max_issues=4)
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=0.95*cm, rightMargin=0.95*cm, topMargin=0.75*cm, bottomMargin=0.75*cm)
    story = []
    story += _sb_cover_story(dataset_name, period_label, styles)
    story += _sb_executive_story(intel, df_all, account_summary, edge_rows, period_label, styles)
    story += _sb_momentum_first_story(df_all, period_label, styles)
    story += _sb_takeaways_story(intel, df_all, account_summary, edge_rows, period_label, styles)
    story += _sb_5w1h_story(intel, styles)
    story += _sb_risk_matrix_story(df_all, styles)
    for idx, section in enumerate(issue_sections, start=1):
        story += _sb_issue_story(section, period_label, idx, styles)
    story += _sb_watchlist_story(account_summary, edge_rows, styles)
    story += _sb_network_story(edge_rows, styles)
    story += _sb_forecasting_story(df_all, styles)
    story += _sb_action_evidence_story(df_all, account_summary, edge_rows, styles)
    story += _sb_evidence_story(df_all, styles)
    story += _sb_appendix_tables_story(df_all, account_summary, edge_rows, styles)
    doc.build(story, onFirstPage=lambda c, d: _sb_canvas_background(c, d, cover=True), onLaterPages=lambda c, d: _sb_canvas_background(c, d, cover=False))
    buffer.seek(0)
    return buffer.getvalue()


def create_full_intelligence_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
    G: nx.Graph | None,
    account_clusters: Dict[str, int],
    cluster_info: Dict[int, Dict[str, str]],
    risk_threshold: float,
    priority_threshold: float,
    sim_threshold: float,
    node_size_base: int,
    period_label: str,
) -> bytes:
    if HAS_REPORTLAB:
        try:
            return _create_full_intelligence_pdf_report_reportlab(dataset_name, df_all, account_summary, edge_rows, period_label)
        except Exception as exc:
            try:
                st.warning(f'Gagal membuat Full Report template baru, memakai template lama. Detail: {exc}')
            except Exception:
                pass
    return create_visual_pdf_report(
        dataset_name,
        df_all,
        account_summary,
        edge_rows,
        strategic_recommendations,
        G,
        account_clusters,
        cluster_info,
        risk_threshold,
        priority_threshold,
        sim_threshold,
        node_size_base,
        include_appendices=True,
    )

# ============================================================
# SIDEBAR / CONTROL PANEL
# ============================================================
if "analysis_cache" not in st.session_state:
    st.session_state["analysis_cache"] = {}
if "sna_params" not in st.session_state:
    st.session_state["sna_params"] = {
        "sim_threshold": 0.35,
        "node_size_base": 22,
        "max_edges_per_node": 3,
        "min_pair_count_visual": 1,
        "label_top_n": 14,
    }


MONTH_NAME_ID = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
    7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}
MONTH_DEFAULT_MOMENTUM = {
    1: ("Awal Tahun / Refleksi", "Sosial-Keagamaan"),
    2: ("Demokrasi / Pemilu", "Sosial-Politik"),
    3: ("Ramadan / Idulfitri", "Hari Besar Islam"),
    4: ("Ramadan / Idulfitri", "Hari Besar Islam"),
    5: ("Hari Buruh / Keadilan Sosial", "Nasional-Sosial"),
    6: ("Pancasila / Hijrah Sistem", "Nasional-Ideologis"),
    7: ("Remaja / Kampus / Rekrutmen Halus", "Sosial-Keagamaan"),
    8: ("Kemerdekaan / Nasionalisme", "Nasional"),
    9: ("Sejarah / Konflik Ideologi", "Nasional-Ideologis"),
    10: ("Hari Santri / Sumpah Pemuda", "Nasional-Keagamaan"),
    11: ("Hari Pahlawan / Heroisme", "Nasional"),
    12: ("Natal / Tahun Baru / Konflik Global", "Lintas-Isu"),
}
MOMENTUM_KEYWORDS = {
    "Ramadan / Idulfitri": ["ramadan", "romadhon", "puasa", "iftar", "tarawih", "idul fitri", "lebaran", "zakat", "nuzulul quran"],
    "Demokrasi / Pemilu": ["pemilu", "pilpres", "pilkada", "mencoblos", "demokrasi", "tps", "pemungutan suara"],
    "Kemerdekaan / Nasionalisme": ["17 agustus", "kemerdekaan", "merah putih", "nkri", "pancasila", "bendera", "nasionalisme", "hari kemerdekaan"],
    "Hari Santri / Sumpah Pemuda": ["hari santri", "santri", "sumpah pemuda", "pemuda", "aswaja"],
    "Natal / Tahun Baru / Konflik Global": ["natal", "tahun baru", "kristen", "gereja", "paus"],
    "Palestina / Konflik Global": ["palestina", "gaza", "syam", "suriah", "hts", "ghazwatul hind", "sudan", "ummat", "ummat global"],
    "Keadilan Sosial / Oligarki": ["oligarki", "buruh", "upah", "tambang", "pajak", "korupsi", "ekonomi"],
}

def _safe_series(df_source: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df_source.columns:
        return df_source[col].fillna(default).astype(str)
    return pd.Series([default] * len(df_source), index=df_source.index, dtype=object)


def enrich_periodicity_columns(df_source: pd.DataFrame) -> pd.DataFrame:
    df_source = df_source.copy()
    if "post_datetime" not in df_source.columns:
        return df_source

    valid_dt = df_source["post_datetime"]
    if valid_dt.notna().any():
        months = valid_dt.dt.month
        df_source["periode_bulan"] = _safe_series(df_source, "periode_bulan", "")
        blank = df_source["periode_bulan"].astype(str).str.strip().eq("")
        df_source.loc[blank, "periode_bulan"] = valid_dt.dt.strftime("%Y-%m")
        df_source["nama_bulan"] = _safe_series(df_source, "nama_bulan", "")
        blank = df_source["nama_bulan"].astype(str).str.strip().eq("")
        df_source.loc[blank, "nama_bulan"] = months.map(MONTH_NAME_ID)
        df_source["kuartal"] = _safe_series(df_source, "kuartal", "")
        blank = df_source["kuartal"].astype(str).str.strip().eq("")
        df_source.loc[blank, "kuartal"] = "Q" + (((months - 1) // 3) + 1).astype("Int64").astype(str)
    else:
        for col in ["periode_bulan", "nama_bulan", "kuartal"]:
            if col not in df_source.columns:
                df_source[col] = ""

    for col in ["momentum", "jenis_momentum", "narasi_periode", "catatan_periode"]:
        if col not in df_source.columns:
            df_source[col] = ""
        df_source[col] = df_source[col].fillna("").astype(str)

    clean_series = df_source["clean_text"] if "clean_text" in df_source.columns else df_source["isi_postingan"].astype(str).apply(preprocess_text)

    def infer_momentum(row):
        current = str(row.get("momentum", "")).strip()
        if current:
            return current
        txt = str(row.get("clean_text", "")).lower()
        for label, kws in MOMENTUM_KEYWORDS.items():
            if any(kw in txt for kw in kws):
                return label
        dt = row.get("post_datetime")
        if pd.notna(dt):
            return MONTH_DEFAULT_MOMENTUM.get(int(dt.month), ("Momentum Umum", "Umum"))[0]
        return "Momentum Umum"

    df_source["momentum"] = df_source.apply(infer_momentum, axis=1)

    def infer_jenis(row):
        cur = str(row.get("jenis_momentum", "")).strip()
        if cur:
            return cur
        dt = row.get("post_datetime")
        if pd.notna(dt):
            return MONTH_DEFAULT_MOMENTUM.get(int(dt.month), ("Momentum Umum", "Umum"))[1]
        mom = str(row.get("momentum", "")).lower()
        if "ramadan" in mom or "fitri" in mom:
            return "Hari Besar Islam"
        if "palestina" in mom or "konflik" in mom or "syam" in mom:
            return "Internasional"
        if "kemerdekaan" in mom or "pancasila" in mom or "santri" in mom:
            return "Nasional"
        return "Umum"

    df_source["jenis_momentum"] = df_source.apply(infer_jenis, axis=1)
    return df_source


def build_momentum_insight(df_source: pd.DataFrame) -> Dict[str, object]:
    if df_source is None or df_source.empty:
        return {
            "available": False,
            "summary_text": "Belum ada data momentum.",
            "dominant_momentum": "Belum terdefinisi",
            "dominant_type": "Belum terdefinisi",
            "dominant_narratives": [],
            "dominant_accounts": [],
            "momentum_counts": pd.DataFrame(columns=["momentum", "jumlah_post"]),
            "timeline": pd.DataFrame(columns=["periode_bulan", "jumlah_post", "high_risk", "prioritas"]),
            "momentum_narrative": pd.DataFrame(),
            "watchlist": pd.DataFrame(),
        }
    working = enrich_periodicity_columns(df_source)
    mom_col = "momentum"
    if mom_col not in working.columns:
        return {
            "available": False,
            "summary_text": "Kolom momentum belum tersedia.",
            "dominant_momentum": "Belum terdefinisi",
            "dominant_type": "Belum terdefinisi",
            "dominant_narratives": [],
            "dominant_accounts": [],
            "momentum_counts": pd.DataFrame(columns=["momentum", "jumlah_post"]),
            "timeline": pd.DataFrame(columns=["periode_bulan", "jumlah_post", "high_risk", "prioritas"]),
            "momentum_narrative": pd.DataFrame(),
            "watchlist": pd.DataFrame(),
        }
    working[mom_col] = working[mom_col].replace("", "Momentum Umum")
    momentum_counts = (working.groupby([mom_col, "jenis_momentum"], as_index=False)
                         .agg(jumlah_post=("post_id", "count"),
                              entitas=("entity_id", "nunique"),
                              high_risk=("indikator_radikal_final", "sum"),
                              prioritas=("prioritas_flag", "sum"),
                              avg_risk=("final_risk_score", "mean"))
                         .sort_values(["jumlah_post", "avg_risk"], ascending=False)
                         .reset_index(drop=True))
    momentum_counts_explicit = momentum_counts[momentum_counts[mom_col].astype(str).str.strip().ne("Momentum Umum")].copy()
    dom_source = momentum_counts_explicit if not momentum_counts_explicit.empty else momentum_counts
    dominant_momentum = dom_source.iloc[0][mom_col] if not dom_source.empty else "Belum terdefinisi"
    dominant_type = dom_source.iloc[0]["jenis_momentum"] if not dom_source.empty else "Belum terdefinisi"

    dominant_subset = working[working[mom_col].astype(str) == str(dominant_momentum)].copy()
    dominant_narratives = []
    if not dominant_subset.empty and "semantic_label" in dominant_subset.columns:
        dominant_narratives = [f"{idx} ({val} post)" for idx, val in dominant_subset["semantic_label"].value_counts().head(3).items()]
    dominant_accounts = []
    if not dominant_subset.empty:
        dom_acc = (dominant_subset.groupby(["entity_name", "entity_id"], as_index=False)
                     .agg(total_post=("post_id", "count"), avg_risk=("final_risk_score", "mean"), prioritas=("prioritas_flag", "sum"))
                     .sort_values(["avg_risk", "prioritas", "total_post"], ascending=False)
                     .head(3))
        dominant_accounts = [f"{row['entity_name']} ({row['entity_id']}) | avg risk {float(row['avg_risk']):.1f}% | {int(row['total_post'])} post" for _, row in dom_acc.iterrows()]

    timeline = pd.DataFrame(columns=["periode_bulan", "jumlah_post", "high_risk", "prioritas", "momentum_dominan"])
    if "periode_bulan" in working.columns and working["periode_bulan"].astype(str).str.strip().ne("").any():
        timeline = (working.groupby("periode_bulan", as_index=False)
                      .agg(jumlah_post=("post_id", "count"),
                           high_risk=("indikator_radikal_final", "sum"),
                           prioritas=("prioritas_flag", "sum")))
        top_mom_per_period = (working.groupby(["periode_bulan", mom_col]).size().reset_index(name="n")
                                .sort_values(["periode_bulan", "n"], ascending=[True, False])
                                .drop_duplicates("periode_bulan")
                                .rename(columns={mom_col: "momentum_dominan"})[["periode_bulan", "momentum_dominan"]])
        timeline = timeline.merge(top_mom_per_period, on="periode_bulan", how="left").sort_values("periode_bulan")
    momentum_narrative = pd.pivot_table(
        working,
        index=mom_col,
        columns="semantic_label",
        values="post_id",
        aggfunc="count",
        fill_value=0,
    )
    watchlist = (working.groupby([mom_col, "entity_name", "entity_id"], as_index=False)
                   .agg(total_post=("post_id", "count"), avg_risk=("final_risk_score", "mean"), prioritas=("prioritas_flag", "sum"), narasi_dominan=("semantic_label", lambda x: Counter(x.astype(str)).most_common(1)[0][0] if len(x) else "-"))
                   .sort_values(["avg_risk", "prioritas", "total_post"], ascending=False))
    top_narr_txt = ", ".join(dominant_narratives[:2]) if dominant_narratives else "narasi dominan belum menonjol"
    summary_text = (
        f"Momentum dominan saat ini adalah {dominant_momentum} ({dominant_type}) dengan "
        f"{int(dom_source.iloc[0]['jumlah_post']) if not dom_source.empty else 0} posting. "
        f"Pada momentum ini, narasi yang paling menempel ialah {top_narr_txt}. "
        "Momentum perlu dibaca sebagai konteks eksploitasi isu: kapan sebuah narasi dipopulerkan, siapa aktornya, dan apakah ia muncul sebagai variasi musiman atau sebagai upaya amplifikasi yang sengaja ditunggangi."
    )
    return {
        "available": True,
        "summary_text": summary_text,
        "dominant_momentum": dominant_momentum,
        "dominant_type": dominant_type,
        "dominant_narratives": dominant_narratives,
        "dominant_accounts": dominant_accounts,
        "momentum_counts": momentum_counts,
        "timeline": timeline,
        "momentum_narrative": momentum_narrative,
        "watchlist": watchlist,
    }


def render_momentum_charts(df_source: pd.DataFrame, momentum_insight: Dict[str, object]):
    if not momentum_insight.get("available"):
        st.info("Belum ada data momentum yang dapat divisualisasikan.")
        return
    mc = momentum_insight["momentum_counts"].copy()
    tl = momentum_insight["timeline"].copy()
    heat = momentum_insight["momentum_narrative"].copy()
    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        if not tl.empty:
            fig_tl = px.line(tl, x="periode_bulan", y=["jumlah_post", "high_risk", "prioritas"], markers=True)
            apply_plotly_theme(fig_tl, "Timeline Periode vs Risiko")
            fig_tl.update_layout(legend_title_text="")
            st.plotly_chart(fig_tl, use_container_width=True)
        else:
            st.info("Timeline periode belum tersedia.")
    with c2:
        top_mc = mc.head(8)
        if not top_mc.empty:
            fig_mc = px.bar(top_mc.sort_values("jumlah_post"), x="jumlah_post", y="momentum", orientation="h", color="jenis_momentum")
            apply_plotly_theme(fig_mc, "Momentum Dominan")
            st.plotly_chart(fig_mc, use_container_width=True)
        else:
            st.info("Belum ada sebaran momentum.")
    if heat is not None and not heat.empty:
        heat2 = heat.copy()
        if len(heat2) > 12:
            heat2 = heat2.iloc[:12]
        fig_heat = px.imshow(heat2, aspect="auto", color_continuous_scale="Reds", labels=dict(x="Narasi", y="Momentum", color="Jumlah"))
        apply_plotly_theme(fig_heat, "Heatmap Momentum vs Narasi")
        st.plotly_chart(fig_heat, use_container_width=True)


def build_momentum_intel_brief_lines(df_source: pd.DataFrame, momentum_insight: Dict[str, object]) -> List[str]:
    if not momentum_insight.get("available"):
        return ["Belum ada informasi momentum yang cukup untuk dibaca sebagai layer intelijen."]
    mc = momentum_insight["momentum_counts"]
    dom = momentum_insight.get("dominant_momentum", "Belum terdefinisi")
    dtype = momentum_insight.get("dominant_type", "Belum terdefinisi")
    dom_narr = momentum_insight.get("dominant_narratives", [])
    dom_acc = momentum_insight.get("dominant_accounts", [])
    lines = [f"Momentum dominan yang paling dieksploitasi saat ini adalah {dom} ({dtype})."]
    if dom_narr:
        lines.append(f"Narasi yang paling menempel pada momentum ini: {', '.join(dom_narr[:3])}.")
    if dom_acc:
        lines.append(f"Aktor yang paling menonjol pada momentum ini: {', '.join(dom_acc[:2])}.")
    if not mc.empty:
        top3 = ", ".join([f"{row['momentum']} ({int(row['jumlah_post'])} post)" for _, row in mc.head(3).iterrows()])
        lines.append(f"Tiga momentum paling menonjol: {top3}.")
    lines.append("Secara intelijen, momentum penting karena menunjukkan kapan narasi tertentu paling mudah menumpang isu aktual, hari besar, atau peristiwa simbolik.")
    lines.append("Bila pola momentum dominan berulang pada akun yang sama dan disertai relasi jejaring kuat, maka perlu dibaca sebagai eksploitasi isu, bukan sekadar kebetulan musiman.")
    return lines


def build_active_analysis_context(period_label: str, momentum_insight: Dict[str, object], selected_momentum: str = "Semua Momentum", selected_jenis_momentum: str = "Semua Jenis", selected_kuartal: str = "Semua Kuartal") -> List[str]:
    lines = [f"Periode aktif: {period_label}."]
    if selected_momentum != "Semua Momentum":
        lines.append(f"Filter momentum aktif: {selected_momentum}.")
    elif momentum_insight.get("available"):
        lines.append(f"Momentum dominan terdeteksi: {momentum_insight.get('dominant_momentum','-')} ({momentum_insight.get('dominant_type','-')}).")
    if selected_jenis_momentum != "Semua Jenis":
        lines.append(f"Jenis momentum yang difokuskan: {selected_jenis_momentum}.")
    if selected_kuartal != "Semua Kuartal":
        lines.append(f"Kuartal aktif: {selected_kuartal}.")
    dom_narr = momentum_insight.get("dominant_narratives", [])
    if dom_narr:
        lines.append(f"Narasi yang paling menempel pada momentum aktif: {', '.join(dom_narr[:2])}.")
    return lines


def render_active_analysis_context(period_label: str, momentum_insight: Dict[str, object], selected_momentum: str = "Semua Momentum", selected_jenis_momentum: str = "Semua Jenis", selected_kuartal: str = "Semua Kuartal"):
    lines = build_active_analysis_context(period_label, momentum_insight, selected_momentum, selected_jenis_momentum, selected_kuartal)
    section_intro(
        "Konteks Analisis Aktif",
        "Panel ini menjelaskan konteks periodisasi dan momentum yang sedang dibaca sistem, agar operator dan pimpinan tidak hanya melihat narasi secara lepas dari waktu dan peristiwa.",
    )
    for line in lines:
        st.markdown(f"- {line}")


st.sidebar.markdown("## Control Panel")
with st.sidebar:
    st.markdown("### Sistem")
    tokenizer_indobert, model_indobert, id2label_indobert = load_indobert_model()
    embedding_model = load_embedding_model()

    if tokenizer_indobert is not None:
        st.markdown('<span class="status-pill status-ok">IndoBERT Active</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-danger">IndoBERT Inactive</span>', unsafe_allow_html=True)

    if embedding_model is not None:
        st.markdown('<span class="status-pill status-ok">MiniLM Active</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-warn">MiniLM Fallback TF-IDF</span>', unsafe_allow_html=True)

    st.caption("Skor risiko utama dibangun dari rule-based, IndoBERT, dan MiniLM/TF-IDF semantic similarity.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload dataset CSV",
        type=["csv"],
        help="Format umum: Fb Name, UID, Follower, Post ID, Konten, Jmh Like, Jmh Comment, Jmh Share",
    )

    st.markdown("### Parameter Analisis Utama")
    risk_threshold = st.slider("Threshold risiko final (%)", 40, 90, 65, 1)
    priority_threshold = st.slider("Threshold prioritas investigasi (%)", 50, 95, 75, 1)
    anomaly_contamination = st.slider("Proporsi anomali engagement", 0.05, 0.25, 0.12, 0.01)

    st.markdown("### Periodisasi & Mode Analisis")
    enable_period_filter = st.checkbox("Aktifkan filter periode", value=False)
    default_start = datetime.now().date().replace(day=1)
    default_end = datetime.now().date()
    period_start = st.date_input("Tanggal awal", value=default_start, disabled=not enable_period_filter)
    period_end = st.date_input("Tanggal akhir", value=default_end, disabled=not enable_period_filter)
    briefing_focus = st.selectbox(
        "Fokus brief pimpinan",
        ["Semua Isu", "Delegitimasi / Doktrin", "Ajakan / Demolisi", "Rekrutmen / Baiat", "Glorifikasi", "Intoleransi", "Anti Moderasi", "Konflik Global"],
        index=0,
    )

    st.markdown("### Format Laporan")
    report_mode = st.radio(
        "Pilih jenis PDF",
        ["Full Report", "Executive Summary"],
        index=1,
        help="Executive Summary diprioritaskan untuk paparan pimpinan dengan format 5W+1H dan analisis intelijen singkat.",
    )
    run_analysis = st.button("▶️ Submit & Jalankan Analisis", use_container_width=True)

    st.markdown("---")
    st.markdown("### Kontrol SNA & Cosine")
    with st.form("sna_control_form", clear_on_submit=False):
        sim_threshold_input = st.slider("Ambang cosine similarity", 0.10, 0.80, float(st.session_state["sna_params"]["sim_threshold"]), 0.01)
        node_size_base_input = st.slider("Ukuran dasar node", 10, 60, int(st.session_state["sna_params"]["node_size_base"]), 1)
        max_edges_per_node_input = st.slider("Maks edge visual per akun", 1, 6, int(st.session_state["sna_params"]["max_edges_per_node"]), 1)
        min_pair_count_visual_input = st.slider("Min pasangan post per edge", 1, 4, int(st.session_state["sna_params"]["min_pair_count_visual"]), 1)
        label_top_n_input = st.slider("Jumlah label node yang ditampilkan", 6, 25, int(st.session_state["sna_params"]["label_top_n"]), 1)
        sna_apply = st.form_submit_button("🔄 Terapkan Pengaturan SNA", use_container_width=True)
    if sna_apply:
        st.session_state["sna_params"] = {
            "sim_threshold": float(sim_threshold_input),
            "node_size_base": int(node_size_base_input),
            "max_edges_per_node": int(max_edges_per_node_input),
            "min_pair_count_visual": int(min_pair_count_visual_input),
            "label_top_n": int(label_top_n_input),
        }
        st.success("Pengaturan SNA diperbarui. Analisis utama tetap dipakai dari cache sesi bila parameter utama tidak berubah.")

    sim_threshold = float(st.session_state["sna_params"]["sim_threshold"])
    node_size_base = int(st.session_state["sna_params"]["node_size_base"])
    max_edges_per_node = int(st.session_state["sna_params"]["max_edges_per_node"])
    min_pair_count_visual = int(st.session_state["sna_params"]["min_pair_count_visual"])
    label_top_n = int(st.session_state["sna_params"]["label_top_n"])

if not uploaded:
    render_front_header(
        indobert_active=tokenizer_indobert is not None,
        embedding_active=embedding_model is not None,
        semantic_source_label="MiniLM embeddings" if embedding_model is not None else "MiniLM / TF-IDF fallback",
    )
    section_intro(
        "Unggah dataset untuk memulai analisis",
        "Aplikasi akan membangun skor hybrid rule-based + IndoBERT + MiniLM, menekan false positive melalui konteks kontra/pemberitaan, serta menghasilkan PDF report.",
    )
    render_landing_cards()
    st.stop()

uploaded_bytes = uploaded.getvalue()
df_preview = load_csv_safe(io.BytesIO(uploaded_bytes))
if df_preview is None:
    st.stop()

df_preview = parse_post_datetime_columns(df_preview)
df_preview = enrich_periodicity_columns(df_preview)
with st.sidebar:
    st.caption(f"Preview data: {len(df_preview):,} baris | Kolom tanggal valid: {int(df_preview['has_valid_datetime'].sum()) if 'has_valid_datetime' in df_preview.columns else 0:,}")

has_canonical_account = df_preview["canonical_account_id"].astype(str).str.strip().ne("").any() if "canonical_account_id" in df_preview.columns else False
with st.sidebar:
    st.markdown("### Analisis Akun")
    account_identity_mode = st.radio(
        "Identitas akun untuk ringkasan & SNA",
        ["UID Asli", "Canonical Entity"] if has_canonical_account else ["UID Asli"],
        index=0,
        help="Gunakan UID asli untuk menjaga integritas data. Gunakan Canonical Entity bila dataset sudah memiliki pemetaan alias/canonical_account_id yang tervalidasi.",
    )
    st.caption("Mode ini mempengaruhi ringkasan akun, SNA, dan briefing operasional.")

use_canonical_entity = has_canonical_account and account_identity_mode == "Canonical Entity"

momentum_options_preview = ["Semua Momentum"] + sorted([x for x in df_preview.get("momentum", pd.Series(dtype=str)).astype(str).str.strip().unique().tolist() if x])
jenis_momentum_options_preview = ["Semua Jenis"] + sorted([x for x in df_preview.get("jenis_momentum", pd.Series(dtype=str)).astype(str).str.strip().unique().tolist() if x])
kuartal_options_preview = ["Semua Kuartal"] + sorted([x for x in df_preview.get("kuartal", pd.Series(dtype=str)).astype(str).str.strip().unique().tolist() if x])
with st.sidebar:
    st.markdown("### Analisis Momentum")
    selected_momentum = st.selectbox("Momentum", momentum_options_preview, index=0, help="Gunakan filter ini untuk membaca eksploitasi isu berdasarkan momentum tematik.")
    selected_jenis_momentum = st.selectbox("Jenis momentum", jenis_momentum_options_preview, index=0)
    selected_kuartal = st.selectbox("Kuartal", kuartal_options_preview, index=0)
    if momentum_options_preview[1:]:
        st.caption(f"Momentum tersedia: {', '.join(momentum_options_preview[1:6])}{'...' if len(momentum_options_preview) > 6 else ''}")

main_analysis_params = {
    "risk_threshold": risk_threshold,
    "priority_threshold": priority_threshold,
    "anomaly_contamination": anomaly_contamination,
    "enable_period_filter": enable_period_filter,
    "period_start": str(period_start),
    "period_end": str(period_end),
    "selected_momentum": selected_momentum,
    "selected_jenis_momentum": selected_jenis_momentum,
    "selected_kuartal": selected_kuartal,
    "use_canonical_entity": use_canonical_entity,
}
analysis_cache_key = make_analysis_cache_key(hashlib.md5(uploaded_bytes).hexdigest(), main_analysis_params)
analysis_cache = st.session_state["analysis_cache"]
analysis_ready = analysis_cache_key in analysis_cache

if not analysis_ready and not run_analysis:
    render_front_header(
        indobert_active=tokenizer_indobert is not None,
        embedding_active=embedding_model is not None,
        semantic_source_label="MiniLM embeddings" if embedding_model is not None else "MiniLM / TF-IDF fallback",
    )
    section_intro(
        "Preview dataset sebelum analisis",
        "Sistem kini memakai tombol submit agar proses besar tidak langsung berjalan. Cek struktur data, periodisasi, lalu klik Submit & Jalankan Analisis. Perubahan pengaturan SNA tidak akan menjalankan ulang analisis utama setelah hasil tersimpan di cache sesi.",
    )
    st.dataframe(df_preview.head(30), use_container_width=True, hide_index=True)
    st.info("Setelah parameter utama siap, klik tombol Submit & Jalankan Analisis di sidebar. Pengaturan SNA cukup diterapkan lewat tombol khusus tanpa mengulang NLP dari nol.")
    st.stop()

cache_notice = st.empty()
progress_placeholder = st.empty()

if analysis_ready:
    cached = analysis_cache[analysis_cache_key]
    df = cached["df"].copy()
    account_summary = cached["account_summary"].copy()
    high_risk_df = cached["high_risk_df"].copy()
    priority_df = cached["priority_df"].copy()
    negative_radical_df = cached["negative_radical_df"].copy()
    borderline_review_df = cached["borderline_review_df"].copy()
    alias_review_df = cached["alias_review_df"].copy()
    feature_matrix_sna = cached["feature_matrix_sna"]
    user_keyword_map = cached["user_keyword_map"]
    account_narrative_profiles = cached["account_narrative_profiles"]
    sna_source = cached["sna_source"]
    cache_notice.info("Analisis utama diambil dari cache sesi. Jika Anda hanya mengubah threshold cosine, topik SNA, atau ukuran node, sistem tidak menghitung ulang preprocessing/NLP dari awal.")
else:
    df = df_preview.copy()
    if enable_period_filter and "post_datetime" in df.columns and df["post_datetime"].notna().any():
        start_ts = pd.Timestamp(period_start)
        end_ts = pd.Timestamp(period_end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        df = df[(df["post_datetime"].notna()) & (df["post_datetime"] >= start_ts) & (df["post_datetime"] <= end_ts)].copy()
        if df.empty:
            st.error("Tidak ada data pada rentang periode yang dipilih.")
            st.stop()

    df = df.reset_index(drop=True)
    df["_row_pos"] = np.arange(len(df), dtype=int)
    df = enrich_periodicity_columns(df)
    if selected_momentum != "Semua Momentum" and "momentum" in df.columns:
        df = df[df["momentum"].astype(str) == str(selected_momentum)].copy()
    if selected_jenis_momentum != "Semua Jenis" and "jenis_momentum" in df.columns:
        df = df[df["jenis_momentum"].astype(str) == str(selected_jenis_momentum)].copy()
    if selected_kuartal != "Semua Kuartal" and "kuartal" in df.columns:
        df = df[df["kuartal"].astype(str) == str(selected_kuartal)].copy()
    if df.empty:
        st.error("Tidak ada data setelah filter periode/momentum diterapkan.")
        st.stop()
    df = df.reset_index(drop=True)
    df["_row_pos"] = np.arange(len(df), dtype=int)

    progress_bar = progress_placeholder.progress(2, text="Memulai analisis dan menyiapkan dataset...")
    df = prepare_entity_columns(df, use_canonical=use_canonical_entity)
    progress_bar.progress(10, text="Dataset dimuat, normalisasi akun dan entitas selesai...")

    # ============================================================
    # PREPROCESSING & FEATURE ENGINEERING
    # ============================================================
    df["clean_text"] = df["isi_postingan"].apply(preprocess_text)
    df["total_engagement"] = df["jumlah_like"] + df["jumlah_komentar"] + df["jumlah_share"]
    df["sentimen_rule"] = df["isi_postingan"].apply(detect_sentiment_rule)
    progress_bar.progress(22, text="Preprocessing teks dan normalisasi obfuscation selesai...")

    rule_signal_rows = []
    rule_reasons = []
    rule_scores = []
    for text_item in df["isi_postingan"].tolist():
        signals = extract_rule_signals(text_item)
        score, reason = compute_rule_score(signals)
        rule_signal_rows.append(signals)
        rule_scores.append(score)
        rule_reasons.append(reason)

    rule_df = pd.DataFrame([
        {
            "lexicon_hit_count": s["lexicon_hit_count"],
            "category_hit_count": s["category_hit_count"],
            "anti_hit_count": s["anti_hit_count"],
            "reporting_hit_count": s["reporting_hit_count"],
            "quote_hit_count": s["quote_hit_count"],
            "negation_hit_count": s["negation_hit_count"],
            "call_hit_count": s["call_hit_count"],
            "praise_hit_count": s["praise_hit_count"],
            "strong_hit_count": s["strong_hit_count"],
            "weak_hit_count": s["weak_hit_count"],
            "dominant_rule_category": s["dominant_rule_category"],
            "lexicon_hits_str": ", ".join(s["lexicon_hits"][:8]),
            "anti_hits_str": ", ".join(s["anti_hits"][:5]),
            "reporting_hits_str": ", ".join(s["reporting_hits"][:5]),
            "quote_hits_str": ", ".join(s["quote_hits"][:4]),
            "negation_hits_str": ", ".join(s["negation_hits"][:4]),
        }
        for s in rule_signal_rows
    ])

    for col in rule_df.columns:
        df[col] = rule_df[col]

    df["rule_score"] = rule_scores
    df["rule_reason"] = rule_reasons
    df["indikator_radikal_rule"] = (df["rule_score"] >= 55).astype(int)
    progress_bar.progress(35, text="Rule engine dan analisis konteks selesai...")

    STOPWORDS_TFIDF = list(stopwords_id_manual)
    tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words=STOPWORDS_TFIDF)
    X_tfidf = tfidf.fit_transform(df["clean_text"])

    llm_result = indo_sentiment_predict(df["clean_text"].tolist(), tokenizer_indobert, model_indobert, id2label_indobert)
    df["llm_sentiment_label"] = llm_result["label"]
    df["llm_sentiment_score"] = llm_result["score"]
    df["negative_prob"] = llm_result["negative_prob"]
    df["neutral_prob"] = llm_result["neutral_prob"]
    df["positive_prob"] = llm_result["positive_prob"]

    semantic_result = compute_semantic_scores(
        df["clean_text"].tolist(),
        embedding_model,
        tfidf,
        X_tfidf,
    )
    df["semantic_score"] = semantic_result["semantic_score"]
    df["semantic_similarity"] = semantic_result["semantic_similarity"]
    df["semantic_anti_score"] = semantic_result["semantic_anti_score"]
    df["semantic_margin"] = semantic_result["semantic_margin"]
    df["semantic_label"] = semantic_result["semantic_label"]
    feature_matrix_sna = semantic_result["feature_matrix"]
    sna_source = semantic_result["semantic_source"]
    progress_bar.progress(52, text="IndoBERT dan semantic similarity selesai dihitung...")

    indobert_scores = []
    for _, row in df.iterrows():
        score = 100 * (0.82 * row["negative_prob"] + 0.40 * row["neutral_prob"] + 0.12 * row["positive_prob"])
        if row["praise_hit_count"] > 0 or row["call_hit_count"] > 0:
            score += row["positive_prob"] * 18
        if row["anti_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
            score -= 10
        if row["reporting_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
            score -= 8
        if row["quote_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
            score -= 6
        indobert_scores.append(clamp(score))

    df["indobert_score"] = indobert_scores

    final_scores = []
    for _, row in df.iterrows():
        score = 0.48 * row["rule_score"] + 0.26 * row["indobert_score"] + 0.26 * row["semantic_score"]
        if row["call_hit_count"] > 0 and row["semantic_label"] in ["Ajakan Kekerasan", "Rekrutmen / Baiat"]:
            score += 8
        if row["praise_hit_count"] > 0 and row["semantic_label"] == "Glorifikasi Martir":
            score += 5
        if row["strong_hit_count"] >= 2:
            score += 5
        if row["semantic_margin"] >= 20:
            score += 3

        suppression_context = row["anti_hit_count"] + row["reporting_hit_count"] + row["quote_hit_count"] + row["negation_hit_count"]
        if suppression_context > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0 and row["strong_hit_count"] == 0:
            score -= min(6 + suppression_context * 2, 16)
        if row["anti_hit_count"] > 0 and row["semantic_anti_score"] >= 35 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0:
            score = min(score, 38)
        if row["reporting_hit_count"] > 0 and row["semantic_margin"] < 10 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
            score = min(score, 44)
        if row["quote_hit_count"] > 0 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
            score = min(score, 46)
        if row["negation_hit_count"] > 0 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0:
            score = min(score, 42)
        final_scores.append(clamp(score))

    df["final_risk_score"] = final_scores
    df["risk_level"] = df["final_risk_score"].apply(assign_risk_level)
    df["indikator_radikal_final"] = (df["final_risk_score"] >= risk_threshold).astype(int)

    iso = IsolationForest(contamination=anomaly_contamination, random_state=42)
    try:
        df["anomali_numeric"] = iso.fit_predict(df[["total_engagement"]])
        df["anomali_flag"] = df["anomali_numeric"].map({1: "Normal", -1: "Anomali"})
    except Exception as e:
        st.warning(f"Analisis anomali gagal: {e}")
        df["anomali_numeric"] = 1
        df["anomali_flag"] = "Unknown"

    engagement_pct = df["total_engagement"].rank(pct=True).fillna(0)
    df["engagement_percentile"] = engagement_pct
    df["priority_score"] = df["final_risk_score"] + (df["anomali_flag"].eq("Anomali") * 10) + df["engagement_percentile"] * 8
    df["priority_score"] = df["priority_score"].clip(0, 100)
    df["priority_level"] = df["priority_score"].apply(assign_priority_level)
    df["prioritas_flag"] = (df["priority_score"] >= priority_threshold).astype(int)

    df["alasan_deteksi"] = df.apply(build_detection_reason, axis=1)
    df["saran_tindak_lanjut"] = df.apply(generate_recommendation_for_post, axis=1)
    progress_bar.progress(68, text="Skor final, prioritas, dan rekomendasi operasional selesai...")

    account_narrative_profiles = build_account_narrative_profiles(df, id_col="entity_id", name_col="entity_name", label_col="entity_label")
    for uid, profile in account_narrative_profiles.items():
        mask = df["entity_id"].astype(str) == str(uid)
        df.loc[mask, "account_dominant_narrative"] = profile.get("dominant_narrative", "Tidak terdefinisi")
        df.loc[mask, "account_narrative_mix"] = profile.get("narrative_mix", "-")
        df.loc[mask, "account_narrative_diversity"] = profile.get("narrative_diversity", 0)
        df.loc[mask, "account_entity_label"] = profile.get("entity_label", str(uid))
        df.loc[mask, "account_source_uid_count"] = profile.get("source_uid_count", 1)
        df.loc[mask, "account_source_uid_list"] = profile.get("source_uid_list", str(uid))

    account_summary = (
        df.groupby(["entity_id", "entity_name"], as_index=False)
        .agg(
            total_posts=("post_id", "count"),
            high_risk_posts=("indikator_radikal_final", "sum"),
            priority_posts=("prioritas_flag", "sum"),
            avg_risk=("final_risk_score", "mean"),
            max_risk=("final_risk_score", "max"),
            total_engagement=("total_engagement", "sum"),
            dominant_narrative=("account_dominant_narrative", lambda x: Counter([v for v in x if pd.notna(v)]).most_common(1)[0][0] if len([v for v in x if pd.notna(v)]) > 0 else "Tidak terdefinisi"),
            narrative_mix=("account_narrative_mix", lambda x: Counter([v for v in x if pd.notna(v)]).most_common(1)[0][0] if len([v for v in x if pd.notna(v)]) > 0 else "-"),
            narrative_diversity=("account_narrative_diversity", "max"),
            source_uid_count=("user_id", "nunique"),
            source_uid_list=("user_id", lambda x: ", ".join(sorted(set(map(str, x)))[:8])),
        )
        .rename(columns={"entity_id": "user_id", "entity_name": "nama"})
        .sort_values(["avg_risk", "high_risk_posts", "total_engagement"], ascending=False)
    )

    high_risk_df = df[df["final_risk_score"] >= risk_threshold].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
    priority_df = df[df["priority_score"] >= priority_threshold].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
    negative_radical_df = df[(df["negative_prob"] >= 0.50) & (df["final_risk_score"] >= risk_threshold)].copy().sort_values("priority_score", ascending=False)
    borderline_review_df = df[(df["final_risk_score"].between(max(risk_threshold - 15, 40), risk_threshold - 0.01)) & ((df["anti_hit_count"] > 0) | (df["reporting_hit_count"] > 0) | (df["quote_hit_count"] > 0) | (df["negation_hit_count"] > 0))].copy().sort_values("final_risk_score", ascending=False)

    alias_review_df = build_alias_review_table(df)
    user_keyword_map = get_user_keyword_map(df, tfidf, top_n=8, id_col="entity_id")

    analysis_cache[analysis_cache_key] = {
        "df": df.copy(),
        "account_summary": account_summary.copy(),
        "high_risk_df": high_risk_df.copy(),
        "priority_df": priority_df.copy(),
        "negative_radical_df": negative_radical_df.copy(),
        "borderline_review_df": borderline_review_df.copy(),
        "alias_review_df": alias_review_df.copy(),
        "feature_matrix_sna": feature_matrix_sna,
        "user_keyword_map": user_keyword_map,
        "account_narrative_profiles": account_narrative_profiles,
        "sna_source": sna_source,
    }
    st.session_state["last_analysis_key"] = analysis_cache_key
    progress_bar.progress(76, text="Analisis utama selesai. Hasil disimpan ke cache sesi untuk SNA dan komparasi cosine.")

# SNA prep (dihitung terpisah agar perubahan cosine/topik tidak memicu ulang NLP utama)
df_rad = df[df["final_risk_score"] >= risk_threshold].copy()
radical_posts_map = df_rad.groupby("entity_id").size().to_dict() if not df_rad.empty else {}
total_posts_map = df.groupby("entity_id").size().to_dict()
cluster_info = {
    0: {"color": "#ef4444", "label": "Delegitimasi / Doktrin"},
    1: {"color": "#3b82f6", "label": "Ajakan / Demolisi"},
    2: {"color": "#facc15", "label": "Rekrutmen / Baiat"},
    3: {"color": "#a855f7", "label": "Glorifikasi Martir"},
    4: {"color": "#fb7185", "label": "Intoleransi Identitas"},
    5: {"color": "#14b8a6", "label": "Anti Moderasi / Ulama"},
    6: {"color": "#f97316", "label": "Importasi Konflik"},
}

progress_bar = progress_placeholder.progress(80, text="Menyusun visual SNA dan komparasi threshold cosine...")
G, G_visual, edge_rows, edge_rows_visual, account_clusters = build_sna_bundle_for_posts(
    df_rad,
    feature_matrix_sna,
    sim_threshold,
    total_posts_map,
    radical_posts_map,
    user_keyword_map,
    account_narrative_profiles,
    max_edges_per_node,
    min_pair_count_visual,
)
threshold_comparison_df = build_similarity_threshold_comparison(
    feature_matrix_sna[df_rad["_row_pos"].astype(int).tolist()] if len(df_rad) >= 2 and "_row_pos" in df_rad.columns else (feature_matrix_sna[:0] if len(df_rad) < 2 else feature_matrix_sna[:len(df_rad)]),
    df_rad[["entity_id", "semantic_label"]].reset_index(drop=True) if len(df_rad) >= 2 else pd.DataFrame(),
    thresholds=sorted(set([0.35, 0.45, 0.55, 0.65, 0.75, round(sim_threshold, 2)])),
    id_col="entity_id",
)
progress_bar.progress(88, text="Visual SNA aktif. Perubahan topik atau cosine hanya memperbarui modul jaringan.")

# Strategic recommendations and PDF report
strategic_recommendations = build_strategic_recommendations(df, account_summary, edge_rows)
operational_queue_df = build_operational_queue(priority_df if not priority_df.empty else high_risk_df)
biltus_bullets = build_biltus_bullets(df, account_summary, edge_rows, risk_threshold, priority_threshold)
dataset_name = getattr(uploaded, "name", "dataset.csv")

prediction_export_columns = [
    "post_id", "nama", "user_id", "entity_id", "entity_name", "post_date", "post_time", "periode_bulan", "nama_bulan", "kuartal", "momentum", "jenis_momentum", "semantic_label",
    "dominant_rule_category", "rule_score", "indobert_score", "semantic_score", "semantic_similarity",
    "semantic_anti_score", "semantic_margin", "final_risk_score", "risk_level", "priority_score",
    "priority_level", "anomali_flag", "total_engagement", "alasan_deteksi", "saran_tindak_lanjut",
    "anti_hits_str", "reporting_hits_str", "quote_hits_str", "negation_hits_str", "lexicon_hits_str",
]
existing_prediction_export_columns = [c for c in prediction_export_columns if c in df.columns]
prediction_export_df = df[existing_prediction_export_columns].copy()
prediction_csv_bytes = prediction_export_df.to_csv(index=False).encode("utf-8-sig")
prediction_file_name = f"hasil_prediksi_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
period_label = format_period_label(df)
momentum_insight = build_momentum_insight(df)
intel_assessment = build_intelligence_assessment(df, account_summary, edge_rows, period_label)
progress_bar.progress(94, text="Menyusun intel brief, evaluasi, dan output laporan...")

if report_mode == "Executive Summary":
    pdf_bytes = create_intelligence_brief_pdf_report(
        dataset_name,
        df,
        account_summary,
        edge_rows,
        period_label,
    )
    report_download_label = "⬇️ Download Intel Brief"
    report_file_name = f"intel_brief_analisis_radikal_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    report_caption = "Mode ringkas untuk pimpinan: berisi warning summary, 5W+1H, analisis intelijen, momentum dominan, implikasi, dan tindak lanjut. Tren isu kini adaptif terhadap periode pendek maupun panjang."
else:
    pdf_bytes = create_full_intelligence_pdf_report(
        dataset_name,
        df,
        account_summary,
        edge_rows,
        strategic_recommendations,
        G_visual,
        account_clusters,
        cluster_info,
        risk_threshold,
        priority_threshold,
        sim_threshold,
        node_size_base,
        period_label,
    )
    report_download_label = "⬇️ Download Full Report"
    report_file_name = f"full_report_analisis_radikal_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    report_caption = "Mode lengkap dengan template strategis yang sama seperti Intel Brief, ditambah lampiran tabel prioritas, akun, dan relasi jaringan."


# ============================================================
# HERO HEADER
# ============================================================
render_front_header(
    indobert_active=tokenizer_indobert is not None,
    embedding_active=embedding_model is not None,
    semantic_source_label=sna_source,
)

progress_bar.progress(100, text="Analisis selesai. Output dashboard, evaluasi, dan laporan siap dipakai.")
progress_placeholder.empty()

st.markdown('<div class="download-box">', unsafe_allow_html=True)
dl_col1, dl_col2, dl_col3 = st.columns([2.7, 1.15, 1.15])
with dl_col1:
    st.markdown("**Download Output Sistem**  ")
    st.caption(report_caption)
    st.caption(f"Format terpilih: {report_mode} | Periode: {period_label}")
    st.caption("CSV hasil prediksi disiapkan untuk evaluasi akurasi luar sistem dan dokumentasi Bab Pengujian/Evaluasi.")
    if not HAS_REPORTLAB:
        st.caption("Mode fallback aktif: PDF dibuat tanpa reportlab agar aplikasi tetap berjalan.")
with dl_col2:
    st.download_button(
        label=report_download_label,
        data=pdf_bytes,
        file_name=report_file_name,
        mime="application/pdf",
        use_container_width=True,
    )
with dl_col3:
    st.download_button(
        label="⬇️ Download Hasil Prediksi CSV",
        data=prediction_csv_bytes,
        file_name=prediction_file_name,
        mime="text/csv",
        use_container_width=True,
    )
st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# SUMMARY METRICS
# ============================================================
total_posts = len(df)
total_users = df["user_id"].nunique()
n_rule = int(df["indikator_radikal_rule"].sum())
n_high_risk = int((df["final_risk_score"] >= risk_threshold).sum())
n_priority = int((df["priority_score"] >= priority_threshold).sum())
n_anomaly = int((df["anomali_flag"] == "Anomali").sum())
mean_rule = float(df["rule_score"].mean())
mean_indobert = float(df["indobert_score"].mean())
mean_semantic = float(df["semantic_score"].mean())
mean_final = float(df["final_risk_score"].mean())


# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "Dashboard",
    "Analisis Narasi",
    "Analisis Momentum",
    "Prioritas Risiko",
    "Skor Hybrid",
    "Peta Jaringan",
    "Biltus Operasional",
    "Rekomendasi",
    "Evaluasi & Uji",
])


# ------------------------------------------------------------
# TAB 1 — DASHBOARD
# ------------------------------------------------------------
with tab1:
    section_intro(
        "Ringkasan Eksekutif",
        "Panel ini memberi gambaran cepat mengenai volume data, hasil analisis hybrid, komponen skor, dan akun yang paling perlu diperhatikan. Prioritas kini tidak hanya berbasis sentimen negative, tetapi berbasis persentase risiko final.",
    )

    cols = st.columns(6)
    cards = [
        ("Total Postingan", f"{total_posts:,}", "Seluruh baris data yang berhasil dimuat"),
        ("Akun Unik", f"{total_users:,}", "Jumlah user_id unik pada dataset"),
        ("Rule Trigger", f"{n_rule:,}", "Posting yang lolos ambang rule score"),
        ("High Risk", f"{n_high_risk:,}", "Posting dengan risk score final di atas threshold"),
        ("Prioritas", f"{n_priority:,}", "Posting dengan priority score investigasi"),
        ("Anomali", f"{n_anomaly:,}", "Engagement tidak wajar menurut IsolationForest"),
    ]
    for col, (label, value, desc) in zip(cols, cards):
        with col:
            metric_card(label, value, desc)

    st.caption(f"Mode identitas akun: {'Canonical Entity' if use_canonical_entity else 'UID Asli'} | Entitas multi-post: {int((account_summary['total_posts'] >= 2).sum())} | Kandidat alias display name: {len(alias_review_df)} | Periode analisis: {period_label}")
    render_active_analysis_context(period_label, momentum_insight, selected_momentum, selected_jenis_momentum, selected_kuartal)

    with st.expander("Ringkasan kualitas data", expanded=False):
        st.dataframe(build_data_quality_summary(df), use_container_width=True, hide_index=True)

    top_left, top_right = st.columns([1.05, 1.15], gap="large")
    with top_left:
        section_intro(
            "Komposisi Skor Rata-rata",
            "Rata-rata komponen risiko memperlihatkan kontribusi rule-based, IndoBERT, dan semantic similarity pada keseluruhan dataset."
        )
        comp_df = pd.DataFrame({
            "Komponen": ["Rule-based", "IndoBERT", "Semantik", "Final"],
            "Skor": [mean_rule, mean_indobert, mean_semantic, mean_final],
        })
        fig_comp = px.bar(
            comp_df,
            x="Komponen",
            y="Skor",
            text="Skor",
            color="Komponen",
            color_discrete_map={
                "Rule-based": "#ef4444",
                "IndoBERT": "#38bdf8",
                "Semantik": "#f59e0b",
                "Final": "#22c55e",
            },
        )
        apply_plotly_theme(fig_comp, "Rata-rata Komponen Risiko (%)")
        fig_comp.update_yaxes(range=[0, 100], title="Skor")
        st.plotly_chart(fig_comp, use_container_width=True)

    with top_right:
        section_intro(
            "Distribusi Level Risiko",
            "Distribusi ini lebih relevan untuk pengambilan keputusan karena memperlihatkan sebaran risiko akhir, bukan sekadar label sentimen."
        )
        risk_dist = df["risk_level"].value_counts().reindex(["Kritis", "Tinggi", "Sedang", "Rendah"], fill_value=0).reset_index()
        risk_dist.columns = ["Level", "Jumlah"]
        fig_risk = px.pie(
            risk_dist,
            names="Level",
            values="Jumlah",
            hole=0.55,
            color="Level",
            color_discrete_map={
                "Kritis": "#ef4444",
                "Tinggi": "#fb7185",
                "Sedang": "#f59e0b",
                "Rendah": "#22c55e",
            },
        )
        apply_plotly_theme(fig_risk, "Distribusi Level Risiko Akhir")
        fig_risk.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_risk, use_container_width=True)

    bottom_left, bottom_right = st.columns([1.2, 1.0], gap="large")
    with bottom_left:
        section_intro(
            "Konten Prioritas Investigasi",
            "Lima posting dengan skor prioritas tertinggi. Panel ini sudah memasukkan komponen hybrid, pengaruh engagement, dan status anomali."
        )
        render_priority_cards(priority_df if not priority_df.empty else high_risk_df, limit=5)

    with bottom_right:
        section_intro(
            "Akun dengan Paparan Risiko Tertinggi",
            "Akun dirangking berdasarkan rata-rata risk score, jumlah posting high risk, dan akumulasi engagement."
        )
        top_accounts = account_summary.head(10)
        if not top_accounts.empty:
            fig_top_users = px.bar(
                top_accounts.sort_values("avg_risk", ascending=True),
                x="avg_risk",
                y="nama",
                orientation="h",
                text="high_risk_posts",
                color="avg_risk",
                color_continuous_scale="Reds",
            )
            apply_plotly_theme(fig_top_users, "Top Akun berdasarkan Rata-rata Risk Score")
            fig_top_users.update_layout(yaxis_title="", xaxis_title="Avg Risk Score")
            fig_top_users.update_coloraxes(showscale=False)
            st.plotly_chart(fig_top_users, use_container_width=True)
        else:
            st.info("Belum ada akun yang memenuhi ambang risiko.")


# ------------------------------------------------------------
# TAB 2 — ANALISIS NARASI
# ------------------------------------------------------------
with tab2:
    section_intro(
        "Analisis Narasi dan Lexicon",
        "Selain WordCloud, panel ini memperlihatkan kategori lexicon yang paling sering muncul dan konteks yang menurunkan false positive, seperti narasi kontra-radikalisme atau pemberitaan."
    )

    narasi_left, narasi_right = st.columns(2, gap="large")
    with narasi_left:
        category_counts = pd.Series({
            group: int(df["dominant_rule_category"].eq(group).sum()) for group in LEXICON_GROUPS.keys()
        }).reset_index()
        category_counts.columns = ["Kategori", "Jumlah"]
        fig_cat = px.bar(
            category_counts,
            x="Kategori",
            y="Jumlah",
            color="Kategori",
            color_discrete_sequence=["#ef4444", "#3b82f6", "#f59e0b", "#22c55e", "#a855f7"],
        )
        apply_plotly_theme(fig_cat, "Kategori Lexicon Dominan")
        st.plotly_chart(fig_cat, use_container_width=True)

    with narasi_right:
        context_df = pd.DataFrame({
            "Konteks": ["Kontra / Edukatif", "Pemberitaan / Aparat", "Tanpa konteks penekan"],
            "Jumlah": [
                int((df["anti_hit_count"] > 0).sum()),
                int((df["reporting_hit_count"] > 0).sum()),
                int(((df["anti_hit_count"] == 0) & (df["reporting_hit_count"] == 0)).sum()),
            ],
        })
        fig_ctx = px.pie(
            context_df,
            names="Konteks",
            values="Jumlah",
            hole=0.50,
            color="Konteks",
            color_discrete_map={
                "Kontra / Edukatif": "#22c55e",
                "Pemberitaan / Aparat": "#38bdf8",
                "Tanpa konteks penekan": "#ef4444",
            },
        )
        apply_plotly_theme(fig_ctx, "Konteks yang Mempengaruhi False Positive")
        fig_ctx.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_ctx, use_container_width=True)

    wc1, wc2 = st.columns(2, gap="large")
    with wc1:
        section_intro("WordCloud Semua Postingan", "Kata dominan dari keseluruhan dataset setelah pembersihan teks.")
        plot_wordcloud_from_series(df["clean_text"], title="WordCloud - Semua Postingan")

    with wc2:
        section_intro("WordCloud High Risk", "Kata dominan dari posting dengan risk score final di atas threshold.")
        plot_wordcloud_from_series(high_risk_df["clean_text"], title="WordCloud - High Risk")

    section_intro(
        "Sampel Lexicon dan Konteks",
        "Tabel ini membantu memeriksa mengapa suatu posting dinaikkan atau diturunkan skornya oleh rule engine."
    )
    st.dataframe(
        df[[
            "user_id", "nama", "isi_postingan", "lexicon_hits_str", "anti_hits_str",
            "reporting_hits_str", "dominant_rule_category", "rule_score", "final_risk_score"
        ]].sort_values("final_risk_score", ascending=False).head(50),
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------
# TAB 3 — ANALISIS MOMENTUM
# ------------------------------------------------------------
with tab3:
    section_intro(
        "Analisis Momentum dan Periodisasi",
        "Panel ini membaca isu tidak hanya sebagai narasi, tetapi juga sebagai eksploitasi momentum. Gunakan untuk melihat momentum dominan, narasi yang menempel pada momentum tertentu, dan akun yang konsisten aktif lintas periode."
    )
    st.markdown(f"**Ringkasan Momentum:** {momentum_insight.get('summary_text', 'Belum ada ringkasan momentum.')}" )
    st.caption("Relevansi momentum: sistem membaca kapan sebuah narasi menumpang peristiwa, hari besar, atau isu simbolik. Jadi momentum tidak menggantikan narasi, melainkan memberi konteks mengapa narasi itu muncul pada periode tertentu.")
    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mc = momentum_insight.get('momentum_counts', pd.DataFrame())
    watch = momentum_insight.get('watchlist', pd.DataFrame())
    dominant_momentum = momentum_insight.get('dominant_momentum', 'Belum terdefinisi')
    dominant_type = momentum_insight.get('dominant_type', 'Belum terdefinisi')
    with mcol1:
        metric_card('Momentum Dominan', dominant_momentum if dominant_momentum else '-', 'Momentum yang paling sering ditunggangi narasi saat ini')
    with mcol2:
        metric_card('Jenis Momentum', dominant_type if dominant_type else '-', 'Klasifikasi untuk membaca konteks intelijen')
    with mcol3:
        metric_card('Momentum Terekam', f"{len(mc):,}", 'Jumlah momentum unik yang terbaca dalam periode aktif')
    with mcol4:
        metric_card('Akun Watchlist', f"{watch['entity_id'].nunique() if not watch.empty and 'entity_id' in watch.columns else 0:,}", 'Entitas yang muncul pada peta momentum')

    render_momentum_charts(df, momentum_insight)

    section_intro(
        "Nilai Tambah Intelijen dari Momentum",
        "Momentum membantu membedakan apakah narasi muncul secara organik, musiman, atau sengaja menumpang peristiwa tertentu untuk memperbesar resonansi."
    )
    for line in build_momentum_intel_brief_lines(df, momentum_insight):
        st.markdown(f"- {line}")

    det_left, det_right = st.columns([1.05, 1.0], gap='large')
    with det_left:
        section_intro('Tabel Momentum Dominan', 'Gunakan tabel ini untuk membaca volume, entitas, high risk, dan prioritas per momentum.')
        if not mc.empty:
            st.dataframe(mc.head(20), use_container_width=True, hide_index=True)
        else:
            st.info('Belum ada data momentum untuk ditampilkan.')
    with det_right:
        section_intro('Watchlist Akun per Momentum', 'Panel ini menyorot akun yang paling menonjol pada momentum tertentu.')
        if not watch.empty:
            st.dataframe(watch.head(20), use_container_width=True, hide_index=True)
        else:
            st.info('Belum ada watchlist akun berbasis momentum.')

# ------------------------------------------------------------
# TAB 4 — PRIORITAS RISIKO
# ------------------------------------------------------------
with tab4:
    section_intro(
        "Prioritas Risiko Operasional",
        "Panel ini memusatkan perhatian pada posting dengan risk score dan priority score tertinggi. Fokus utamanya adalah risiko hybrid, bukan hanya sentimen negative."
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("High Risk", int(len(high_risk_df)))
    with m2:
        st.metric("Prioritas Investigasi", int(len(priority_df)))
    with m3:
        st.metric("Negative + High Risk", int(len(negative_radical_df)))
    with m4:
        st.metric("Engagement Tertinggi", int(df["total_engagement"].max()) if not df.empty else 0)

    pr_left, pr_right = st.columns([1.05, 1.0], gap="large")
    with pr_left:
        section_intro(
            "Daftar Prioritas Investigasi",
            "Urutan berikut memperhitungkan final risk, anomali engagement, dan percentile engagement."
        )
        render_priority_cards(priority_df if not priority_df.empty else high_risk_df, limit=8)

    with pr_right:
        section_intro(
            "Sebaran Risk vs Engagement",
            "Scatter ini membantu melihat konten berisiko tinggi yang sekaligus mendapat jangkauan tidak wajar."
        )
        scatter_df = df.copy()
        fig_scatter = px.scatter(
            scatter_df,
            x="total_engagement",
            y="final_risk_score",
            color="anomali_flag",
            size="priority_score",
            hover_data=["nama", "user_id", "semantic_label", "risk_level"],
            color_discrete_map={
                "Anomali": "#ef4444",
                "Normal": "#38bdf8",
                "Unknown": "#94a3b8",
            },
        )
        apply_plotly_theme(fig_scatter, "Sebaran Risk Score vs Engagement")
        fig_scatter.update_layout(xaxis_title="Total Engagement", yaxis_title="Final Risk Score (%)")
        st.plotly_chart(fig_scatter, use_container_width=True)

        hist_df = priority_df if not priority_df.empty else high_risk_df
        if not hist_df.empty:
            fig_hist = px.histogram(
                hist_df,
                x="priority_score",
                color="risk_level",
                nbins=15,
                color_discrete_map={
                    "Kritis": "#ef4444",
                    "Tinggi": "#fb7185",
                    "Sedang": "#f59e0b",
                    "Rendah": "#22c55e",
                },
            )
            apply_plotly_theme(fig_hist, "Distribusi Priority Score")
            fig_hist.update_layout(xaxis_title="Priority Score (%)", yaxis_title="Jumlah Postingan")
            st.plotly_chart(fig_hist, use_container_width=True)

    if not borderline_review_df.empty:
        section_intro(
            "Konten Borderline yang Perlu Review Manual",
            "Subset ini membantu meminimalkan false positive: skor berada di bawah threshold final tetapi ada konteks kontra, berita, kutipan, atau negasi."
        )
        st.dataframe(
            borderline_review_df[[
                "user_id", "nama", "isi_postingan", "final_risk_score", "rule_score",
                "semantic_score", "semantic_label", "anti_hits_str", "reporting_hits_str",
                "quote_hits_str", "negation_hits_str"
            ]].head(40),
            use_container_width=True,
            hide_index=True,
        )

    section_intro(
        "Tabel Lengkap Prioritas",
        "Gunakan tabel ini untuk penelaahan manual secara lebih detail."
    )
    table_source = priority_df if not priority_df.empty else high_risk_df
    if not table_source.empty:
        st.dataframe(
            table_source[[
                "user_id", "nama", "isi_postingan", "risk_level", "priority_level",
                "rule_score", "indobert_score", "semantic_score", "final_risk_score",
                "priority_score", "anomali_flag", "alasan_deteksi", "saran_tindak_lanjut"
            ]].head(100),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Belum ada posting yang melewati threshold risiko.")


# ------------------------------------------------------------
# TAB 5 — SKOR HYBRID
# ------------------------------------------------------------
with tab5:
    section_intro(
        "Skor Hybrid Rule-based + IndoBERT + Semantik",
        "Tab ini menjelaskan bagaimana tiga komponen diubah menjadi persentase risiko. Pendekatan ini lebih mendalam daripada formula lama yang hanya menggabungkan rule-based dan IndoBERT secara sederhana."
    )

    hy_left, hy_right = st.columns([1.1, 1.0], gap="large")
    with hy_left:
        comp_table = (
            df.sort_values(["final_risk_score", "priority_score"], ascending=False)[[
                "user_id", "nama", "isi_postingan", "rule_score", "indobert_score",
                "semantic_score", "final_risk_score", "priority_score", "risk_level",
                "semantic_label", "alasan_deteksi"
            ]].head(120)
        )
        st.dataframe(comp_table, use_container_width=True, hide_index=True)

    with hy_right:
        dist_components = pd.DataFrame({
            "Komponen": np.repeat(["Rule-based", "IndoBERT", "Semantik"], len(df)),
            "Skor": np.concatenate([df["rule_score"], df["indobert_score"], df["semantic_score"]]),
        })
        fig_box = px.box(
            dist_components,
            x="Komponen",
            y="Skor",
            color="Komponen",
            color_discrete_map={
                "Rule-based": "#ef4444",
                "IndoBERT": "#38bdf8",
                "Semantik": "#f59e0b",
            },
        )
        apply_plotly_theme(fig_box, "Sebaran Tiga Komponen Skor")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

        semantic_dist = df["semantic_label"].value_counts().reset_index()
        semantic_dist.columns = ["Label Semantik", "Jumlah"]
        fig_sem = px.bar(
            semantic_dist,
            x="Label Semantik",
            y="Jumlah",
            color="Label Semantik",
            color_discrete_sequence=["#ef4444", "#f59e0b", "#3b82f6", "#22c55e"],
        )
        apply_plotly_theme(fig_sem, "Narasi Semantik Dominan")
        st.plotly_chart(fig_sem, use_container_width=True)

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">Formula Hybrid</div>
                <div class="section-subtitle">
                    <ul>
                        <li><b>Rule score</b>: intensitas lexicon, ajakan, glorifikasi, dan konteks penekan.</li>
                        <li><b>IndoBERT score</b>: probabilitas negative/neutral/positive yang diterjemahkan ke risiko.</li>
                        <li><b>Semantic score</b>: kemiripan dengan prototype narasi ajakan kekerasan, rekrutmen, glorifikasi, dan takfiri.</li>
                        <li><b>Final risk</b>: 48% rule-based + 26% IndoBERT + 26% semantik, lalu disesuaikan lagi bila konteks kontra atau pemberitaan kuat.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------
# TAB 6 — PETA JARINGAN
# ------------------------------------------------------------
with tab6:
    section_intro(
        "Peta Jaringan Narasi",
        f"Graph visual dibangun dari entitas analitik yang memiliki posting dengan final risk di atas {risk_threshold}%. Pembacaan dibagi menjadi empat panel: overview network, detail ego network, heatmap akun-vs-narasi, dan review alias agar lebih mudah dipakai operator.",
    )
    render_active_analysis_context(period_label, momentum_insight, selected_momentum, selected_jenis_momentum, selected_kuartal)
    topic_options = ["Semua Narasi"] + sorted(df_rad["semantic_label"].dropna().astype(str).unique().tolist()) if not df_rad.empty else ["Semua Narasi"]
    selected_topic_for_sna = st.selectbox("Fokus SNA per narasi / topik", topic_options, index=0, help="Gunakan opsi ini untuk menyederhanakan pembacaan jaringan berdasarkan narasi tertentu.")
    topic_posts_df, topic_edge_df = build_topic_filtered_view(df_rad, edge_rows, selected_topic_for_sna)
    if selected_topic_for_sna != "Semua Narasi":
        st.caption(f"Mode fokus aktif: {selected_topic_for_sna}. Visual graph, tabel edge, dan heatmap kini dihitung dari subset topik yang dipilih, tanpa mengulang analisis utama dari awal.")
        G_focus, G_visual_focus, edge_rows_focus, edge_rows_visual_focus, account_clusters_focus = build_sna_bundle_for_posts(
            topic_posts_df,
            feature_matrix_sna,
            sim_threshold,
            total_posts_map,
            radical_posts_map,
            user_keyword_map,
            account_narrative_profiles,
            max_edges_per_node,
            min_pair_count_visual,
        )
    else:
        G_focus, G_visual_focus = G, G_visual
        edge_rows_focus, edge_rows_visual_focus = edge_rows, edge_rows_visual
        account_clusters_focus = account_clusters

    sna_tab1, sna_tab2, sna_tab3, sna_tab4 = st.tabs([
        "Overview Network", "Detail Akun", "Heatmap Narasi", "Review Alias"
    ])

    with sna_tab1:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-subtitle">
                    <span class="legend-dot" style="background:#ef4444;"></span>Delegitimasi / Doktrin &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#3b82f6;"></span>Ajakan / Demolisi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#facc15;"></span>Rekrutmen / Baiat &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#a855f7;"></span>Glorifikasi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#fb7185;"></span>Intoleransi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#14b8a6;"></span>Anti Moderasi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#f97316;"></span>Konflik Global
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if G_focus.number_of_nodes() == 0:
            st.info("Belum cukup data untuk membangun graph SNA pada threshold/topik saat ini.")
        else:
            graph_cols = st.columns(5)
            with graph_cols[0]:
                st.metric("Node Penuh", G_focus.number_of_nodes())
            with graph_cols[1]:
                st.metric("Edge Penuh", G_focus.number_of_edges())
            with graph_cols[2]:
                st.metric("Node Visual", G_visual_focus.number_of_nodes() if G_visual_focus.number_of_nodes() else G_focus.number_of_nodes())
            with graph_cols[3]:
                st.metric("Edge Visual", G_visual_focus.number_of_edges() if G_visual_focus.number_of_edges() else G_focus.number_of_edges())
            with graph_cols[4]:
                st.metric("Sumber Similarity", sna_source)

            if not threshold_comparison_df.empty:
                st.caption("Ringkasan komparasi threshold cosine (versi lengkap ada di tab Evaluasi & Uji).")
                st.dataframe(threshold_comparison_df[["threshold", "jumlah_node", "jumlah_edge", "avg_similarity"]], use_container_width=True, hide_index=True)

            graph_to_draw = G_visual_focus if G_visual_focus.number_of_nodes() > 0 else G_focus
            pos = nx.spring_layout(graph_to_draw, seed=42, k=0.92)
            edge_traces = []
            relation_color_map = {"Sangat Kuat": "#f8fafc", "Kuat": "#cbd5e1", "Sedang": "#94a3b8", "Lemah": "#64748b"}
            for u, v, data in graph_to_draw.edges(data=True):
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                width = 1.0 + data.get("weight", 0.0) * 3.0
                rel = data.get("relation", "Lemah")
                hover_text = (
                    f"{graph_to_draw.nodes[u].get('label', u)} ↔ {graph_to_draw.nodes[v].get('label', v)}"
                    f"<br>Similarity maksimum: {data.get('weight', 0):.2f}"
                    f"<br>Similarity rata-rata: {data.get('mean_weight', 0):.2f}"
                    f"<br>Relasi: {rel}"
                    f"<br>Pasangan post mirip: {data.get('pair_count', 0)}"
                    f"<br>Shared terms: {data.get('shared_terms', '-')}"
                    f"<br>Shared narratives: {data.get('shared_narratives', '-')}"
                )
                edge_traces.append(
                    go.Scatter(
                        x=[x0, x1, None],
                        y=[y0, y1, None],
                        mode="lines",
                        line=dict(width=width, color=relation_color_map.get(rel, "#94a3b8")),
                        hoverinfo="text",
                        text=[hover_text, hover_text, hover_text],
                        showlegend=False,
                    )
                )

            node_traces = []
            degree_rank = dict(sorted(graph_to_draw.degree, key=lambda x: x[1], reverse=True)[:label_top_n])
            for cid, info in cluster_info.items():
                xs, ys, texts, hovers, sizes = [], [], [], [], []
                for node, attrs in graph_to_draw.nodes(data=True):
                    if int(attrs.get("cluster_id", account_clusters_focus.get(node, 0))) != cid:
                        continue
                    x, y = pos[node]
                    xs.append(x)
                    ys.append(y)
                    total_posts = int(attrs.get("total_posts", 0))
                    rad_posts = int(attrs.get("rad_posts", 0))
                    sizes.append(min(node_size_base + np.sqrt(max(total_posts, 1)) * 10 + rad_posts * 2.5, 95))
                    texts.append(attrs.get("short_label", "") if node in degree_rank else "")
                    hovers.append(
                        f"{attrs.get('label','')}"
                        f"<br>Total posting: {total_posts}"
                        f"<br>Posting high risk: {rad_posts}"
                        f"<br>Narasi dominan: {attrs.get('dominant_narrative', '-')}"
                        f"<br>Campuran narasi: {attrs.get('narrative_mix', '-')}"
                        f"<br>Diversitas narasi: {attrs.get('narrative_diversity', 0)}"
                        f"<br>UID sumber: {attrs.get('source_uid_list', node)}"
                    )
                node_traces.append(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="markers+text",
                        name=info["label"],
                        text=texts,
                        textposition="top center",
                        hovertext=hovers,
                        hoverinfo="text",
                        marker=dict(
                            size=sizes,
                            color=info["color"],
                            line=dict(width=1, color="#111827"),
                            opacity=0.92,
                        ),
                    )
                )

            fig_sna = go.Figure(
                data=edge_traces + node_traces,
                layout=go.Layout(
                    title=f"Overview Network (Visual Disederhanakan)<br><sup>Threshold similarity = {sim_threshold:.2f} | Max edge per entitas = {max_edges_per_node} | Label top {label_top_n} node</sup>",
                    showlegend=True,
                    hovermode="closest",
                    margin=dict(b=20, l=5, r=5, t=70),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.50)",
                    font=dict(color="#e2e8f0"),
                ),
            )
            st.plotly_chart(fig_sna, use_container_width=True)

            net_left, net_right = st.columns([1.0, 1.1], gap="large")
            with net_left:
                section_intro(
                    "Entitas dengan Konektivitas Tertinggi",
                    "Degree tinggi menunjukkan entitas yang terhubung ke lebih banyak entitas lain. Kolom narasi_mix membantu membaca bila satu entitas menyebarkan lebih dari satu tipe narasi."
                )
                top_deg = sorted(graph_to_draw.degree, key=lambda x: x[1], reverse=True)[:10]
                top_deg_rows = []
                for uid, deg in top_deg:
                    top_deg_rows.append({
                        "user_id": uid,
                        "nama": graph_to_draw.nodes[uid].get("label", ""),
                        "degree": deg,
                        "total_posts": graph_to_draw.nodes[uid].get("total_posts", 0),
                        "high_risk_posts": graph_to_draw.nodes[uid].get("rad_posts", 0),
                        "narasi_dominan": graph_to_draw.nodes[uid].get("dominant_narrative", "-"),
                        "narasi_mix": graph_to_draw.nodes[uid].get("narrative_mix", "-"),
                    })
                st.dataframe(pd.DataFrame(top_deg_rows), use_container_width=True, hide_index=True)

            with net_right:
                section_intro(
                    "Relasi Edge Terkuat",
                    "Tabel di bawah mengikuti edge visual yang tampil pada graph. Relasi lengkap tetap masuk ke PDF full report."
                )
                if not topic_edge_df.empty:
                    st.dataframe(topic_edge_df.head(15), use_container_width=True, hide_index=True)
                elif not edge_rows_visual.empty:
                    st.dataframe(edge_rows_visual.head(15), use_container_width=True, hide_index=True)
                elif not edge_rows.empty:
                    st.dataframe(edge_rows.head(15), use_container_width=True, hide_index=True)
                else:
                    st.info("Belum ada edge pada threshold saat ini.")

    with sna_tab2:
        section_intro(
            "Detail Akun / Ego Network",
            "Panel ini lebih efektif untuk operator karena hanya menampilkan satu entitas dan tetangga terdekatnya, beserta profil narasi dan kronologi posting." 
        )
        if G_focus.number_of_nodes() == 0:
            st.info("Belum ada node untuk dianalisis pada threshold/topik aktif.")
        else:
            account_options = {G_focus.nodes[n].get("label", n): n for n in G_focus.nodes()}
            selected_label = st.selectbox("Pilih entitas", list(account_options.keys()))
            selected_node = account_options[selected_label]
            ego = build_ego_graph(G_focus, selected_node, radius=1)
            attrs = G_focus.nodes[selected_node]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total posting", int(attrs.get("total_posts", 0)))
            c2.metric("High risk posts", int(attrs.get("rad_posts", 0)))
            c3.metric("Narasi dominan", attrs.get("dominant_narrative", "-"))
            c4.metric("Diversitas narasi", int(attrs.get("narrative_diversity", 0)))
            st.caption(f"UID sumber: {attrs.get('source_uid_list', selected_node)}")
            st.caption(f"Campuran narasi: {attrs.get('narrative_mix', '-')}")

            if ego.number_of_nodes() > 0:
                pos = nx.spring_layout(ego, seed=42, k=1.1)
                fig_ego = go.Figure()
                for u, v, data in ego.edges(data=True):
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    fig_ego.add_trace(go.Scatter(
                        x=[x0, x1, None], y=[y0, y1, None], mode="lines",
                        line=dict(width=1.2 + data.get("weight", 0) * 3.0, color="#94a3b8"),
                        hoverinfo="text",
                        text=[f"{ego.nodes[u].get('label', u)} ↔ {ego.nodes[v].get('label', v)}<br>Similarity: {data.get('weight', 0):.2f}<br>Shared terms: {data.get('shared_terms', '-')}<br>Shared narratives: {data.get('shared_narratives', '-')}" ] * 3,
                        showlegend=False,
                    ))
                for cid, info in cluster_info.items():
                    xs, ys, texts, hover, sizes = [], [], [], [], []
                    for node, node_attr in ego.nodes(data=True):
                        if int(node_attr.get("cluster_id", 0)) != cid:
                            continue
                        x, y = pos[node]
                        xs.append(x); ys.append(y)
                        texts.append(node_attr.get("short_label", node_attr.get("label", node)))
                        hover.append(f"{node_attr.get('label', node)}<br>Total posting: {node_attr.get('total_posts', 0)}<br>High risk posts: {node_attr.get('rad_posts', 0)}<br>Campuran narasi: {node_attr.get('narrative_mix', '-')}<br>UID sumber: {node_attr.get('source_uid_list', node)}")
                        sizes.append(min(node_size_base + np.sqrt(max(node_attr.get("total_posts", 1), 1)) * 12, 90))
                    if xs:
                        fig_ego.add_trace(go.Scatter(
                            x=xs, y=ys, mode="markers+text", text=texts, textposition="top center",
                            name=info["label"], hovertext=hover, hoverinfo="text",
                            marker=dict(size=sizes, color=info["color"], line=dict(width=1, color="#111827"), opacity=0.94),
                        ))
                fig_ego.update_layout(
                    title="Ego Network Entitas Terpilih",
                    showlegend=True,
                    hovermode="closest",
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.50)",
                    font=dict(color="#e2e8f0"),
                    margin=dict(l=10, r=10, t=60, b=10),
                )
                st.plotly_chart(fig_ego, use_container_width=True)

            entity_posts = df[df["entity_id"].astype(str) == str(selected_node)].copy().sort_values(["final_risk_score", "priority_score"], ascending=False)
            if not entity_posts.empty:
                st.dataframe(
                    entity_posts[[
                        "post_id", "nama", "user_id", "content_type", "is_repost", "semantic_label", "final_risk_score",
                        "priority_score", "anomali_flag", "alasan_deteksi"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

    with sna_tab3:
        section_intro(
            "Heatmap Akun vs Narasi",
            "Visual ini lebih stabil dibaca daripada graph penuh ketika satu entitas menyebarkan beberapa narasi."
        )
        heatmap_fig = build_account_narrative_heatmap(topic_posts_df if selected_topic_for_sna != "Semua Narasi" and not topic_posts_df.empty else df, account_id_col="entity_id", account_name_col="entity_name")
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True)
        else:
            st.info("Belum ada data yang cukup untuk heatmap.")

    with sna_tab4:
        section_intro(
            "Review Alias dan Entity Resolution",
            "Display name yang sama tidak otomatis digabung. Jika dataset menyediakan canonical_account_id tervalidasi, Anda dapat berpindah ke mode Canonical Entity di sidebar."
        )
        if not alias_review_df.empty:
            st.dataframe(alias_review_df, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada kandidat alias pada dataset saat ini.")

# ------------------------------------------------------------
# TAB 7 — BILTUS OPERASIONAL
# ------------------------------------------------------------
with tab7:
    section_intro(
        "Ringkasan Biltus Operasional",
        "Tab ini disusun untuk memudahkan paparan singkat kepada pimpinan atau petugas lapangan. Fokusnya adalah temuan inti, antrean prioritas, akun yang harus dicermati, dan catatan false positive control."
    )

    for bullet in biltus_bullets:
        st.markdown(f"- {bullet}")

    b1, b2 = st.columns([1.05, 1.0], gap="large")
    with b1:
        section_intro(
            "Antrean Prioritas Operasional",
            "Tabel ini siap dipakai untuk briefing singkat. Urutan sudah mengikuti priority score tertinggi."
        )
        if not operational_queue_df.empty:
            st.dataframe(
                operational_queue_df[[
                    "urutan", "nama", "user_id", "final_risk_score", "priority_score", "risk_level",
                    "priority_level", "semantic_label", "anomali_flag", "total_engagement", "alasan_deteksi"
                ]].head(25),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada antrean prioritas operasional.")

    with b2:
        section_intro(
            "Akun Multi-Post yang Perlu Telaah Lintas Konten",
            "Panel ini membantu petugas membaca akun yang membawa lebih dari satu narasi atau memiliki banyak posting high risk."
        )
        multi_post_accounts = account_summary[(account_summary["total_posts"] >= 2) | (account_summary["narrative_diversity"] >= 2)].copy()
        if not multi_post_accounts.empty:
            st.dataframe(
                multi_post_accounts[[
                    "nama", "user_id", "total_posts", "high_risk_posts", "priority_posts", "avg_risk",
                    "dominant_narrative", "narrative_diversity", "source_uid_count"
                ]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada akun multi-post yang menonjol pada threshold saat ini.")


# ------------------------------------------------------------
# TAB 8 — REKOMENDASI
# ------------------------------------------------------------
with tab8:
    section_intro(
        "Rekomendasi Mendalam dan Strategis",
        "Rekomendasi di bawah tidak hanya teknis. Setiap saran diturunkan dari skor hybrid, pola akun, konteks anomali, dan struktur jaringan narasi sehingga lebih konkret untuk tindak lanjut."
    )

    rec1, rec2, rec3, rec4 = st.columns(4)
    with rec1:
        st.metric("Rata-rata Risk Score", f"{mean_final:.1f}%")
    with rec2:
        st.metric("Posting Kritis", int((df["risk_level"] == "Kritis").sum()))
    with rec3:
        st.metric("Prioritas Investigasi", n_priority)
    with rec4:
        st.metric("Akun High Risk", int((account_summary["high_risk_posts"] > 0).sum()))

    left_rec, right_rec = st.columns([1.0, 1.08], gap="large")
    with left_rec:
        section_intro(
            "Akun dengan Indikasi Risiko Tertinggi",
            "Akun berikut memiliki rata-rata risk score tinggi dan jumlah posting high risk terbesar."
        )
        st.dataframe(account_summary.head(10), use_container_width=True, hide_index=True)
        st.caption("Kolom source_uid_count membantu melihat apakah satu entitas merupakan penggabungan canonical entity dari beberapa UID sumber.")

        section_intro(
            "Rekomendasi per Konten Prioritas",
            "Panel ini memetakan konten prioritas ke tindakan yang lebih konkret."
        )
        rec_table = (priority_df if not priority_df.empty else high_risk_df).copy()
        if not rec_table.empty:
            st.dataframe(
                rec_table[[
                    "nama", "user_id", "risk_level", "priority_level", "final_risk_score",
                    "priority_score", "semantic_label", "anomali_flag", "saran_tindak_lanjut"
                ]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada konten prioritas untuk ditindaklanjuti.")

    with right_rec:
        section_intro(
            "Saran Strategis Utama",
            "Setiap saran di bawah kini dilengkapi drill-down agar operator bisa langsung melihat akun terkait, posting terkait, relasi jaringan, dan evidensi deteksi."
        )

        critical_posts_df = df[df["risk_level"] == "Kritis"].copy().sort_values(["priority_score", "final_risk_score"], ascending=False)
        recruitment_posts_df = df[df["semantic_label"] == "Rekrutmen / Baiat"].copy().sort_values(["priority_score", "final_risk_score"], ascending=False)

        top_account_focus_ids = []
        top_account_posts_df = pd.DataFrame()
        if not account_summary.empty:
            top_account_entity_id = str(account_summary.iloc[0]["user_id"])
            top_account_focus_ids = [top_account_entity_id]
            top_account_posts_df = df[df["entity_id"].astype(str) == top_account_entity_id].copy()

        strongest_edge_pair = None
        strongest_edge_posts_df = pd.DataFrame()
        if not edge_rows.empty:
            strongest_edge_pair = (str(edge_rows.iloc[0]["uid_1"]), str(edge_rows.iloc[0]["uid_2"]))
            strongest_edge_posts_df = df[df["entity_id"].astype(str).isin(list(strongest_edge_pair))].copy()

        render_strategy_drilldown(
            title="Saran 1 — Risiko Kritis",
            summary_text=f"Terdapat {len(critical_posts_df):,} posting berisiko kritis. Fokuskan review 24 jam pada akun pembawa, posting dengan priority score tertinggi, dan bukti analitiknya.",
            posts_df=critical_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
        )

        render_strategy_drilldown(
            title="Saran 2 — Rekrutmen / Baiat",
            summary_text=f"Narasi rekrutmen/baiat muncul pada {len(recruitment_posts_df):,} posting. Gunakan panel ini untuk melihat akun perekrut utama, isi posting, dan relasi jaringan yang mengarah pada pola ajakan bergabung.",
            posts_df=recruitment_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
        )

        render_strategy_drilldown(
            title="Saran 3 — Akun Risiko Tertinggi",
            summary_text=(
                f"Akun dengan rata-rata risiko tertinggi saat ini adalah {account_summary.iloc[0]['nama']} ({account_summary.iloc[0]['user_id']}). "
                "Panel ini menampilkan profil akun, daftar posting, dan evidensi yang mendasari rekomendasi."
            ) if not account_summary.empty else "Belum ada akun dominan pada hasil saat ini.",
            posts_df=top_account_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
            focus_entity_ids=top_account_focus_ids,
        )

        render_strategy_drilldown(
            title="Saran 4 — Hubungan Jaringan Terkuat",
            summary_text=(
                f"Relasi terkuat saat ini berada antara {edge_rows.iloc[0]['akun_1']} dan {edge_rows.iloc[0]['akun_2']} dengan similarity {edge_rows.iloc[0]['similarity']:.2f}. "
                "Panel ini membantu menelaah pasangan akun, shared terms, shared narratives, dan posting pembentuk edge."
            ) if not edge_rows.empty else "Belum ada relasi jaringan yang cukup kuat pada threshold saat ini.",
            posts_df=strongest_edge_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
            focus_entity_ids=list(strongest_edge_pair) if strongest_edge_pair else None,
            exact_pair=strongest_edge_pair,
        )

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">Kerangka Tindak Lanjut</div>
                <div class="section-subtitle">
                    <ol>
                        <li><b>Triage risiko:</b> gunakan <i>final risk score</i> untuk menentukan antrian review dan <i>priority score</i> untuk urutan penanganan.</li>
                        <li><b>Validasi manual:</b> cek konteks kutipan, berita, atau kontra-narasi sebelum menyimpulkan status final agar false positive tetap rendah.</li>
                        <li><b>Analisis akun:</b> akun dengan rata-rata risk tinggi dan degree besar layak diperlakukan sebagai hub observasi.</li>
                        <li><b>Intervensi narasi:</b> sesuaikan kontra-narasi dengan label semantik dominan: kekerasan, rekrutmen, glorifikasi, atau takfiri.</li>
                        <li><b>Pelaporan:</b> gunakan PDF report untuk dokumentasi paparan, audit hasil, dan pelacakan tindak lanjut.</li>
                    </ol>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------
# TAB 9 — EVALUASI & UJI
# ------------------------------------------------------------
with tab9:
    section_intro(
        "Evaluasi Internal dan Pengujian Sistem",
        "Tab ini menyiapkan bukti evaluasi dan pengujian yang lebih komprehensif: komparasi threshold cosine similarity, indikator false positive control, hidden sentiment review, dan checklist uji fungsional."
    )

    eval_left, eval_right = st.columns([1.0, 1.0], gap="large")
    with eval_left:
        section_intro(
            "Komparasi Threshold Cosine Similarity",
            "Tabel berikut membantu memilih threshold SNA yang lebih masuk akal secara empiris. Gunakan ini untuk pengujian dan Bab 4."
        )
        threshold_table = threshold_comparison_df.copy()
        if not threshold_table.empty:
            st.dataframe(threshold_table, use_container_width=True, hide_index=True)
        else:
            st.info("Belum cukup data high risk untuk komparasi threshold similarity.")

        section_intro(
            "False Positive Control & Hidden Sentiment",
            "Panel ini menunjukkan bahwa konteks kontra, berita, kutipan, dan negasi menurunkan skor, tetapi tidak otomatis menghapus risiko bila indikator kuat masih muncul."
        )
        fp_rows = pd.DataFrame([
            {"indikator": "Post dengan konteks kontra", "nilai": int((df["anti_hit_count"] > 0).sum())},
            {"indikator": "Post dengan konteks pemberitaan", "nilai": int((df["reporting_hit_count"] > 0).sum())},
            {"indikator": "Post dengan kutipan / referensi", "nilai": int((df["quote_hit_count"] > 0).sum())},
            {"indikator": "Post dengan negasi", "nilai": int((df["negation_hit_count"] > 0).sum())},
            {"indikator": "Borderline review", "nilai": int(len(borderline_review_df))},
        ])
        st.dataframe(fp_rows, use_container_width=True, hide_index=True)

    with eval_right:
        section_intro(
            "5W+1H dan Analisis Intelijen",
            "Ringkasan ini dipakai untuk memastikan produk akhir tidak berhenti pada angka, tetapi berubah menjadi brief intelijen yang siap dipaparkan ke pimpinan."
        )
        five = intel_assessment["fivew1h"]
        st.markdown(f"**Warning Summary**: {intel_assessment['warning']}")
        for k in ["What", "Who", "When", "Where", "Why", "How"]:
            st.markdown(f"- **{k}**: {five[k]}")
        st.markdown("**Analisis Intelijen**")
        for line in intel_assessment["analysis_lines"]:
            st.markdown(f"- {line}")

        section_intro(
            "Checklist Uji Fungsional",
            "Checklist ini membantu dokumentasi pengujian sistem secara praktis."
        )
        checklist_df = pd.DataFrame([
            ("Upload dataset + preview", "Siap"),
            ("Submit button + progress", "Siap"),
            ("Filter periode", "Siap"),
            ("Rule-based + context suppression", "Siap"),
            ("IndoBERT + semantic similarity", "Siap"),
            ("Priority queue + anomaly", "Siap"),
            ("SNA overview + fokus narasi", "Siap"),
            ("PDF intel brief + full report", "Siap"),
            ("CSV hasil prediksi", "Siap"),
        ], columns=["komponen_uji", "status"])
        st.dataframe(checklist_df, use_container_width=True, hide_index=True)


cache_notice.empty()
progress_placeholder.empty()
st.success("Analisis selesai. Sistem kini mendukung submit button, progress bar, periodisasi, intel brief 5W+1H, CSV hasil prediksi, evaluasi threshold similarity, SNA per topik, serta cache sesi agar perubahan cosine/topik tidak memulai analisis utama dari awal.")
