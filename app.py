"""
Tourism Analytics Dashboard — Bali, Malang, Yogyakarta
Final Project Analisis Data Statistik B

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Tourism Analytics · Bali, Malang, Yogyakarta", page_icon="🌴",
                   layout="wide", initial_sidebar_state="expanded")

import theme as T  # noqa: E402
from analysis import build_master  # noqa: E402
from filters import render_sidebar_filters  # noqa: E402

T.inject_css()

pages = {
    "Ringkasan": [
        st.Page("views/1_overview.py", title="Executive Overview", icon=":material/space_dashboard:", default=True),
    ],
    "Analisis": [
        st.Page("views/2_exploration.py", title="Eksplorasi Data", icon=":material/insights:"),
        st.Page("views/3_statistics.py", title="Analisis Statistik", icon=":material/functions:"),
        st.Page("views/4_modeling.py", title="Analisis Lanjutan & Model", icon=":material/hub:"),
    ],
    "Hasil": [
        st.Page("views/5_insights.py", title="Insight & Rekomendasi", icon=":material/lightbulb:"),
        st.Page("views/6_explorer.py", title="Data Explorer", icon=":material/table_view:"),
    ],
}
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large", icon_image=str(Path(__file__).parent / "assets" / "icon.svg"))
pg = st.navigation(pages, position="sidebar")

with st.sidebar:
    render_sidebar_filters()
    b = build_master()
    st.markdown('<div class="sb-label">Tentang dataset</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sb-info"><b>{b["n_full"]:,}</b> transaksi mentah → <b>{len(b["master"]):,}</b> '
        f'setelah deduplikasi<br><b>30</b> objek wisata · <b>{b["master"].UserId.nunique():,}</b> wisatawan<br>'
        f'<b>{b["n_countries"]}</b> negara teridentifikasi · Jan 2013 – Okt 2022<br>'
        '<span style="color:#8FA3BA">Sumber: ulasan TripAdvisor (Dataset 2 FP ADS)</span></div>',
        unsafe_allow_html=True)

pg.run()
