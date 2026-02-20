"""
Streamlit frontend for the Deep-Dive Video Note Taker.

Launch: streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import sys
import os
import importlib

# Add project root to path to import app modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Force reload schemas to avoid caching issues during development
try:
    import app.models.schemas
    importlib.reload(app.models.schemas)
except ImportError:
    pass

from app.models.schemas import StructuredNotes, NoteSection, KeyTimestamp
from app.services.notes_service import generate_docx

import httpx
import streamlit as st

# ── Config ───────────────────────────────────────────────────

API_BASE = "http://localhost:8000/api/v1"
TIMEOUT = httpx.Timeout(900.0, connect=10.0)

# ── Page config ──────────────────────────────────────────────

st.set_page_config(
    page_title="Deep-Dive Video Not Aracı",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — Rich, animated, premium ─────────────────────

def _inject_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Keyframes ────────────────────────────── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to   { opacity: 1; }
    }
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-16px); }
        to   { opacity: 1; transform: translateX(0); }
    }
    @keyframes shimmer {
        0%   { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%      { opacity: 0.5; }
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* ── Hide Streamlit chrome ───────────────── */
    header[data-testid="stHeader"] { display: none !important; }
    #MainMenu { visibility: hidden !important; }
    footer { visibility: hidden !important; }
    div[data-testid="stToolbar"] { display: none !important; }
    div[data-testid="stDecoration"] { display: none !important; }

    /* ── Global ──────────────────────────────── */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background: linear-gradient(145deg, #f0f2f5 0%, #e8ecf1 50%, #f0f2f5 100%);
        color: #1a1a2e;
    }
    .stMarkdown, p, li { color: #1a1a2e; }
    .block-container {
        max-width: 920px !important;
        padding-top: 2rem;
        padding-bottom: 3rem;
        animation: fadeIn 0.4s ease-out;
    }

    /* ── Sidebar — frosted glass ─────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%) !important;
        border-right: none !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    section[data-testid="stSidebar"] h2 {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #a0aec0 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.08) !important;
    }
    section[data-testid="stSidebar"] code {
        background: rgba(255,255,255,0.1) !important;
        color: #7dd3fc !important;
        border: none !important;
    }

    /* Sidebar inputs — force dark on ALL layers */
    section[data-testid="stSidebar"] div.stTextInput > div,
    section[data-testid="stSidebar"] div.stTextInput > div > div,
    section[data-testid="stSidebar"] div.stTextInput [data-baseweb="input"],
    section[data-testid="stSidebar"] div.stTextInput [data-baseweb="base-input"] {
        background: rgba(255,255,255,0.07) !important;
        background-color: rgba(255,255,255,0.07) !important;
        border-color: rgba(255,255,255,0.12) !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] div.stTextInput input,
    section[data-testid="stSidebar"] div.stTextInput input[type="text"],
    section[data-testid="stSidebar"] input {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #7dd3fc !important;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] div.stTextInput > div:focus-within,
    section[data-testid="stSidebar"] div.stTextInput [data-baseweb="input"]:focus-within {
        border-color: #7dd3fc !important;
        background: rgba(255,255,255,0.10) !important;
        background-color: rgba(255,255,255,0.10) !important;
        box-shadow: 0 0 0 2px rgba(125,211,252,0.15) !important;
    }
    section[data-testid="stSidebar"] div.stTextInput input:focus {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    section[data-testid="stSidebar"] div.stTextInput input::placeholder {
        color: rgba(255,255,255,0.3) !important;
        -webkit-text-fill-color: rgba(255,255,255,0.3) !important;
    }
    section[data-testid="stSidebar"] div.stTextInput label {
        color: rgba(255,255,255,0.5) !important;
    }
    /* Sidebar radio */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: #c0c8d4 !important;
        border-radius: 6px;
        padding: 6px 14px;
        font-size: 0.82rem;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255,255,255,0.1) !important;
        border-color: #7dd3fc !important;
        color: #ffffff !important;
    }
    /* Sidebar buttons */
    section[data-testid="stSidebar"] div.stButton button {
        background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
        border: none !important;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.55rem 1rem;
        color: #ffffff !important;
        transition: all 0.25s ease;
        position: relative;
        overflow: hidden;
    }
    section[data-testid="stSidebar"] div.stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.35);
    }
    section[data-testid="stSidebar"] div.stButton button:active {
        transform: translateY(0);
    }
    /* Sidebar alerts */
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
    }
    /* Sidebar file uploader — dark theme */
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] {
        border-color: rgba(255,255,255,0.15) !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] label {
        color: #a0aec0 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] section {
        background: rgba(255,255,255,0.05) !important;
        border: 1px dashed rgba(255,255,255,0.15) !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] section * {
        color: rgba(255,255,255,0.4) !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] button {
        background: rgba(255,255,255,0.08) !important;
        color: #a0aec0 !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 6px !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploader"] button:hover {
        background: rgba(255,255,255,0.14) !important;
        border-color: #7dd3fc !important;
        color: #ffffff !important;
    }
    /* Catch-all: any remaining white bg inside sidebar */
    section[data-testid="stSidebar"] div[data-testid="stFileUploadDropzone"] {
        background: rgba(255,255,255,0.05) !important;
        border-color: rgba(255,255,255,0.12) !important;
    }
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] div[data-testid="stFileUploadDropzone"] span {
        color: rgba(255,255,255,0.35) !important;
        -webkit-text-fill-color: rgba(255,255,255,0.35) !important;
    }

    /* ── Headings — gradient text ────────────── */
    h1 {
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #1a1a2e 0%, #0ea5e9 50%, #6366f1 100%) !important;
        background-size: 200% auto;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        animation: gradientShift 4s ease infinite;
        letter-spacing: -0.03em;
    }
    h2 {
        font-size: 1.3rem !important;
        font-weight: 700 !important;
        color: #1a1a2e !important;
        letter-spacing: -0.02em;
        background: none !important;
        -webkit-background-clip: unset !important;
        -webkit-text-fill-color: #1a1a2e !important;
    }
    h3 {
        font-size: 1.12rem !important;
        font-weight: 700 !important;
        color: #1a1a2e !important;
        letter-spacing: -0.01em;
        background: none !important;
        -webkit-background-clip: unset !important;
        -webkit-text-fill-color: #1a1a2e !important;
        animation: fadeInUp 0.4s ease-out;
    }
    h4 {
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
        margin-top: 1.8em !important;
        margin-bottom: 0.5em !important;
        background: none !important;
        -webkit-background-clip: unset !important;
        -webkit-text-fill-color: #334155 !important;
        animation: slideInLeft 0.35s ease-out;
    }

    /* ── Body text ────────────────────────────── */
    p {
        font-size: 0.92rem;
        line-height: 1.72;
        color: #374151;
    }

    /* ── Dividers ─────────────────────────────── */
    hr {
        border: none !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent, #cbd5e1, transparent) !important;
        margin: 2em 0 !important;
    }

    /* ── Tabs — pill style ────────────────────── */
    div[data-baseweb="tab-list"] {
        background: #ffffff;
        border-radius: 10px;
        padding: 4px;
        border: 1px solid #e2e8f0;
        gap: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        justify-content: center;
    }
    button[data-baseweb="tab"] {
        border-radius: 7px;
        font-weight: 500;
        font-size: 0.87rem;
        color: #1a1a2e;
        background: transparent;
        border: none;
        padding: 0.5rem 1.2rem;
        transition: all 0.2s ease;
    }
    button[data-baseweb="tab"]:hover {
        color: #0ea5e9;
        background: #f1f5f9;
    }
    button[aria-selected="true"] {
        background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: none !important;
        border-radius: 7px !important;
        font-weight: 600;
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.25);
    }

    /* ── Buttons — main area ─────────────────── */
    div.stButton button {
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.55rem 1rem;
        transition: all 0.25s ease;
        position: relative;
        overflow: hidden;
    }
    div.stButton button::after {
        content: '';
        position: absolute;
        top: 0; left: -100%;
        width: 100%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent);
        transition: left 0.5s ease;
    }
    div.stButton button:hover::after {
        left: 100%;
    }
    div.stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    div.stButton button:active {
        transform: translateY(0);
    }
    /* Download button */
    div.stDownloadButton button {
        background: #ffffff;
        color: #4f46e5 !important;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.84rem;
        transition: all 0.2s ease;
    }
    div.stDownloadButton button:hover {
        background: #f0f4ff;
        border-color: #818cf8;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.12);
        transform: translateY(-1px);
    }

    /* ── Timestamp badge ──────────────────────── */
    .ts {
        display: inline-block;
        background: linear-gradient(135deg, #eff6ff, #eef2ff);
        color: #4f46e5;
        padding: 2px 9px;
        border-radius: 5px;
        border: 1px solid rgba(99, 102, 241, 0.15);
        font-size: 0.74rem;
        font-weight: 600;
        margin-right: 6px;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.02em;
        transition: all 0.2s ease;
    }
    .ts:hover {
        background: linear-gradient(135deg, #e0e7ff, #dbeafe);
        border-color: rgba(99, 102, 241, 0.3);
        transform: translateY(-1px);
    }

    /* ── Status dot — animated ────────────────── */
    .dot {
        display: inline-block;
        width: 7px; height: 7px;
        border-radius: 50%;
        margin-right: 7px;
        vertical-align: middle;
    }
    .dot.on {
        background: #22c55e;
        box-shadow: 0 0 6px rgba(34, 197, 94, 0.5);
        animation: pulse 2s ease-in-out infinite;
    }
    .dot.wait {
        background: #eab308;
        box-shadow: 0 0 6px rgba(234, 179, 8, 0.4);
        animation: pulse 1.5s ease-in-out infinite;
    }

    /* ── Inputs — main area ───────────────────── */
    div.stTextInput input {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 8px !important;
        color: #1a1a2e !important;
        font-size: 0.88rem;
        transition: all 0.2s ease;
    }
    div.stTextInput input:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.12) !important;
    }

    /* ── Radio — main area ────────────────────── */
    div[role="radiogroup"] label {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 7px 16px;
        border-radius: 7px;
        margin-right: 6px;
        color: #64748b !important;
        font-size: 0.83rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    div[role="radiogroup"] label:hover {
        border-color: #818cf8;
        color: #4f46e5 !important;
        background: #faf5ff;
    }

    /* ── Chat — clean with subtle borders ────── */
    div[data-testid="stChatMessage"] {
        background: #ffffff !important;
        border: 1px solid #f1f5f9 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        color: #1a1a2e !important;
        animation: fadeInUp 0.3s ease-out;
        transition: border-color 0.2s ease;
        margin-bottom: 6px !important;
    }
    div[data-testid="stChatMessage"]:hover {
        border-color: #e2e8f0 !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        color: #1a1a2e !important;
        font-size: 0.88rem;
        transition: all 0.2s ease;
    }
    div[data-testid="stChatInput"] textarea:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.12) !important;
    }

    /* ── Alerts ───────────────────────────────── */
    div[data-testid="stAlert"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        color: #374151 !important;
        animation: fadeIn 0.3s ease-out;
    }

    /* ── Code ──────────────────────────────────── */
    code {
        background: #f1f5f9 !important;
        color: #4f46e5 !important;
        padding: 2px 6px;
        border-radius: 4px;
        border: none;
        font-size: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ── Expander — clean ─────────────────────── */
    details {
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        background: #ffffff !important;
        transition: all 0.2s ease;
    }
    details:hover {
        border-color: #cbd5e1 !important;
    }
    details summary {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
    }

    /* ── File uploader ────────────────────────── */
    div[data-testid="stFileUploader"] {
        border: 1px dashed #cbd5e1 !important;
        border-radius: 8px;
        transition: border-color 0.2s ease;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #818cf8 !important;
    }

    /* ── Confidence indicator ─────────────────── */
    .conf-indicator {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 8px;
        animation: fadeIn 0.5s ease-out;
    }
    .conf-high { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
    .conf-mid  { background: #fffbeb; color: #a16207; border: 1px solid #fde68a; }
    .conf-low  { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }

    /* ── Citation item ────────────────────────── */
    .cite-item {
        padding: 10px 14px;
        border-bottom: 1px solid #f1f5f9;
        font-size: 0.84rem;
        animation: slideInLeft 0.3s ease-out;
        transition: background 0.15s ease;
    }
    .cite-item:hover {
        background: #fafbfc;
    }
    .cite-item:last-child {
        border-bottom: none;
    }

    /* ── Section block ────────────────────────── */
    .note-section {
        animation: fadeInUp 0.4s ease-out;
        padding: 0 0 0.5rem 0;
    }
    .note-point {
        animation: fadeIn 0.3s ease-out;
        padding-left: 0;
        margin-bottom: 0.5rem;
    }

    /* ── Subtitle ─────────────────────────────── */
    .subtitle {
        color: #64748b;
        font-size: 0.9rem;
        margin-top: -0.4rem;
        margin-bottom: 1.8rem;
        animation: fadeIn 0.6s ease-out;
    }

    /* ── Scrollbar ─────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
    </style>
    """, unsafe_allow_html=True)


_inject_css()


# ── Session state ────────────────────────────────────────────

if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ── Helper functions ─────────────────────────────────────────

def api_call(method: str, endpoint: str, **kwargs) -> dict | None:
    """Make an API call and handle errors gracefully."""
    try:
        url = f"{API_BASE}{endpoint}"
        with httpx.Client(timeout=TIMEOUT) as client:
            if method == "GET":
                resp = client.get(url, params=kwargs.get("params"))
            else:
                resp = client.post(
                    url,
                    json=kwargs.get("json"),
                    data=kwargs.get("data"),
                    files=kwargs.get("files"),
                    params=kwargs.get("params"),
                )
            if resp.status_code == 200:
                return resp.json()
            else:
                st.error(f"API Error ({resp.status_code}): {resp.json().get('detail', 'Unknown error')}")
                return None
    except httpx.ConnectError:
        st.error("Backend sunucusuna ulaşılamıyor. localhost:8000 çalışıyor mu?")
        return None
    except Exception as e:
        st.error(f"İstek başarısız: {e}")
        return None


# ── Sidebar ──────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="padding:8px 0 16px 0;">'
        '<div style="display:flex; align-items:center; gap:10px;">'
        '<span style="font-size:1.5rem;">🎬</span>'
        '<span style="'
        'font-size:1.25rem; font-weight:800; '
        'background:linear-gradient(135deg, #7dd3fc, #818cf8, #c084fc); '
        '-webkit-background-clip:text; -webkit-text-fill-color:transparent; '
        'letter-spacing:-0.03em;'
        '">Deep-Dive</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    input_method = st.radio(
        "Giriş yöntemi",
        ["YouTube URL", "Dosya Yükle"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_method == "YouTube URL":
        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
        if st.button("İndir ve Yükle", use_container_width=True):
            if youtube_url:
                with st.spinner("Ses indiriliyor..."):
                    result = api_call("POST", "/upload", params={"youtube_url": youtube_url})
                    if result:
                        st.session_state.video_id = result["video_id"]
                        st.session_state.processed = False
                        st.session_state.chat_history = []
                        st.success(f"Yüklendi! ID: `{result['video_id']}`")
            else:
                st.warning("Bir URL girin.")

    else:
        uploaded_file = st.file_uploader(
            "Dosya seç",
            type=["mp4", "mp3", "wav", "m4a", "webm"],
            label_visibility="collapsed",
        )
        if st.button("Dosya Yükle", use_container_width=True):
            if uploaded_file:
                with st.spinner("Yükleniyor..."):
                    result = api_call(
                        "POST",
                        "/upload",
                        files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                    )
                    if result:
                        st.session_state.video_id = result["video_id"]
                        st.session_state.processed = False
                        st.session_state.chat_history = []
                        st.success(f"Yüklendi! ID: `{result['video_id']}`")
            else:
                st.warning("Bir dosya seçin.")

    st.markdown("---")

    # Process button
    if st.session_state.video_id and not st.session_state.processed:
        if st.button("Videoyu İşle", use_container_width=True, type="primary"):
            with st.spinner("İşleniyor… (Transkript → Parçalama → Gömme)"):
                result = api_call(
                    "POST",
                    "/process",
                    json={"video_id": st.session_state.video_id},
                )
                if result and result.get("status") == "completed":
                    st.session_state.processed = True
                    st.success(
                        f"{result['segment_count']} segment, "
                        f"{result['chunk_count']} parça"
                    )

    # Status display
    if st.session_state.video_id:
        dot_cls = "on" if st.session_state.processed else "wait"
        status_text = "Hazır" if st.session_state.processed else "Bekliyor"
        st.markdown(
            f'<div style="margin-top:16px; font-size:0.8rem;">'
            f'<span class="dot {dot_cls}"></span> <strong>{status_text}</strong><br>'
            f'<code>{st.session_state.video_id}</code>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ── Main content ─────────────────────────────────────────────

st.markdown("# Deep-Dive Video Not Aracı")
st.markdown(
    '<p class="subtitle">Videoları yapılandırılmış notlara ve aranabilir soru-cevaba dönüştürün.</p>',
    unsafe_allow_html=True,
)

if not st.session_state.video_id:
    st.info("Kenar çubuğundan bir video yükleyin veya YouTube URL yapıştırın.")
    st.stop()

if not st.session_state.processed:
    st.info("Analizi başlatmak için kenar çubuğunda **Videoyu İşle** butonuna tıklayın.")
    st.stop()

# ── Tabs ─────────────────────────────────────────────────────

tab_notes, tab_qa = st.tabs(["Detaylı Notlar", "Soru-Cevap"])

# ── Tab: Structured Notes ────────────────────────────────────

with tab_notes:
    lang_selection = st.radio(
        "Not dili",
        options=["Orijinal Dil", "Türkçe"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )
    lang_code = "tr" if "Türkçe" in lang_selection else "original"

    if st.button("Not Oluştur", key="gen_notes", use_container_width=True):
        with st.spinner("Notlar hazırlanıyor…"):
            result = api_call(
                "GET",
                "/summary",
                params={"video_id": st.session_state.video_id, "language": lang_code}
            )

            if result:
                st.session_state["notes_result"] = result
            else:
                st.error("Notlar oluşturulamadı.")

    if "notes_result" in st.session_state:
        result = st.session_state["notes_result"]

        notes_data = result.get("notes", {})

        if not notes_data:
            st.error("Not verisi bulunamadı.")
        else:
            # DOCX download
            try:
                sections_data = notes_data.get("sections", [])
                sections_obj = [NoteSection(**s) for s in sections_data]

                kt_data = notes_data.get("key_timestamps", [])
                kt_obj = [KeyTimestamp(**k) for k in kt_data]

                notes_obj = StructuredNotes(
                    video_title=notes_data.get("video_title", "İsimsiz"),
                    overall_summary=notes_data.get("overall_summary", ""),
                    sections=sections_obj,
                    key_timestamps=kt_obj
                )

                docx_io = generate_docx(notes_obj)

                st.download_button(
                    label="Word olarak indir (.docx)",
                    data=docx_io,
                    file_name=f"{notes_obj.video_title}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )
            except Exception as e:
                st.warning(f"DOCX oluşturulamadı: {e}")

            # Title
            st.markdown(f"### {notes_data.get('video_title', 'Video Notları')}")

            # Summary
            summary_text = notes_data.get('overall_summary', '')
            if summary_text:
                st.markdown(
                    f'<p style="color:#64748b; font-size:0.9rem; line-height:1.75;">'
                    f'{summary_text}</p>',
                    unsafe_allow_html=True,
                )

            st.divider()

            # Key Timestamps
            if notes_data.get("key_timestamps"):
                st.markdown("#### Zaman Damgaları")
                for item in notes_data["key_timestamps"]:
                    st.markdown(
                        f'<div style="padding:3px 0;">'
                        f'<span class="ts">{item["timestamp"]}</span> '
                        f'<span style="font-size:0.88rem;">{item["topic"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.divider()

            # Sections
            for idx, section in enumerate(notes_data.get("sections", [])):
                ts = section.get("timestamp", "")
                ts_html = f'<span class="ts">{ts}</span> ' if ts else ""
                st.markdown(
                    f'<div class="note-section">'
                    f'<h4 style="animation-delay:{idx*0.05}s">{ts_html}{section.get("title", "Bölüm")}</h4>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                for point in section.get("bullet_points", []):
                    st.markdown(
                        f'<div class="note-point">{point}</div>',
                        unsafe_allow_html=True,
                    )


# ── Tab: Q&A Chat ────────────────────────────────────────────

with tab_qa:
    st.markdown(
        '<p style="color:#64748b; font-size:0.86rem; margin-bottom:1rem;">'
        'Video içeriği hakkında sorular sorun. Yanıtlar transkripte dayalıdır.</p>',
        unsafe_allow_html=True,
    )

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    # Chat input
    question = st.chat_input("Bir soru sorun...")

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Düşünülüyor…"):
                result = api_call(
                    "POST",
                    "/ask",
                    json={
                        "video_id": st.session_state.video_id,
                        "question": question,
                    },
                )

                if result:
                    answer = result.get("answer", "Yanıt alınamadı.")
                    confidence = result.get("confidence", 0.0)
                    citations = result.get("citations", [])

                    # Answer
                    st.markdown(answer)

                    # Confidence — pill indicator
                    if confidence > 0:
                        confidence_pct = int(confidence * 100)
                        if confidence >= 0.7:
                            conf_cls = "conf-high"
                            conf_icon = "&#9679;"
                        elif confidence >= 0.4:
                            conf_cls = "conf-mid"
                            conf_icon = "&#9679;"
                        else:
                            conf_cls = "conf-low"
                            conf_icon = "&#9679;"
                        st.markdown(
                            f'<span class="conf-indicator {conf_cls}">'
                            f'{conf_icon} Güven: {confidence_pct}%</span>',
                            unsafe_allow_html=True,
                        )

                    # Citations — clean expander
                    if citations:
                        with st.expander(f"Kaynaklar ({len(citations)} alıntı)", expanded=False):
                            for i, cit in enumerate(citations, 1):
                                ts = cit.get("timestamp", "")
                                quote = cit.get("quote", "")
                                score = cit.get("score", 0.0)
                                score_pct = int(float(score) * 100)
                                st.markdown(
                                    f'<div class="cite-item">'
                                    f'<span class="ts">{ts}</span> '
                                    f'<span style="color:#94a3b8; font-size:0.75rem; '
                                    f'float:right;">{score_pct}%</span><br>'
                                    f'<span style="color:#64748b;">{quote}</span>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                    # Build content for chat history
                    history_content = answer
                    if citations:
                        history_content += "\n\n**Kaynaklar:**\n"
                        for cit in citations:
                            history_content += f"- [{cit.get('timestamp','')}] {cit.get('quote','')}\n"

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": history_content}
                    )
                else:
                    err_msg = "Yanıt alınamadı. Lütfen tekrar deneyin."
                    st.markdown(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg}
                    )
