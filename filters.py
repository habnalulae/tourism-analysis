"""Filter global yang dibagikan ke semua halaman."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analysis import DESTINATIONS, MODES, build_master

ORIGINS = ["Internasional", "Domestik", "Tidak Diketahui"]
YEAR_MIN, YEAR_MAX = 2013, 2022

DEFAULTS = {
    "f_dest": DESTINATIONS,
    "f_mode": MODES,
    "f_origin": ORIGINS,
    "f_year": (YEAR_MIN, YEAR_MAX),
}


def init_state():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = list(v) if isinstance(v, list) else v


def reset_filters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = list(v) if isinstance(v, list) else v


def render_sidebar_filters():
    init_state()
    st.markdown('<div class="sb-label">Filter global</div>', unsafe_allow_html=True)
    st.multiselect("Destinasi", DESTINATIONS, key="f_dest", placeholder="Pilih destinasi")
    st.multiselect("Jenis perjalanan", MODES, key="f_mode", placeholder="Pilih jenis perjalanan")
    st.multiselect("Asal wisatawan", ORIGINS, key="f_origin", placeholder="Pilih asal")
    st.slider("Tahun kunjungan", YEAR_MIN, YEAR_MAX, key="f_year")
    st.button("Reset filter", on_click=reset_filters, width="stretch")


def is_filtered() -> bool:
    init_state()
    return any(
        (sorted(st.session_state[k]) != sorted(v)) if isinstance(v, list) else st.session_state[k] != v
        for k, v in DEFAULTS.items())


def filtered_master() -> pd.DataFrame:
    init_state()
    m = build_master()["master"]
    y0, y1 = st.session_state["f_year"]
    mask = (m.Destination.isin(st.session_state["f_dest"]) & m.VisitMode.isin(st.session_state["f_mode"])
            & m.Origin.isin(st.session_state["f_origin"]) & m.VisitYear.between(y0, y1))
    return m.loc[mask]


def filter_chips() -> list[tuple[str, str]]:
    """Chip ringkas untuk header yang menunjukkan filter aktif."""
    init_state()
    if not is_filtered():
        return [("Filter: <b>seluruh data</b>", "")]
    s = st.session_state
    out = []
    if sorted(s.f_dest) != sorted(DESTINATIONS):
        out.append((f"Destinasi: <b>{', '.join(s.f_dest) or '—'}</b>", "teal"))
    if sorted(s.f_mode) != sorted(MODES):
        out.append((f"Perjalanan: <b>{', '.join(s.f_mode) or '—'}</b>", "teal"))
    if sorted(s.f_origin) != sorted(ORIGINS):
        out.append((f"Asal: <b>{', '.join(s.f_origin) or '—'}</b>", "teal"))
    if tuple(s.f_year) != (YEAR_MIN, YEAR_MAX):
        out.append((f"Tahun: <b>{s.f_year[0]}–{s.f_year[1]}</b>", "teal"))
    return out


def empty_guard(df: pd.DataFrame) -> bool:
    if df.empty:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Ubah atau reset filter di sidebar.")
        return True
    return False
