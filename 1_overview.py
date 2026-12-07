import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from analysis import DESTINATIONS, build_master, chi_square_tests, destination_summary
from filters import empty_guard, filter_chips, filtered_master, is_filtered

C = T.C
b = build_master()
full = b["master"]
m = filtered_master()

T.page_header(
    "Executive Overview",
    "Bagaimana wisatawan menilai Bali, Malang, dan Yogyakarta?",
    "Ringkasan preferensi, rating, dan segmentasi wisatawan dari ulasan TripAdvisor pada 30 objek wisata "
    "di tiga destinasi. Seluruh angka mengikuti hasil analisis notebook final project dan menyesuaikan filter di sidebar.",
    [("Periode kunjungan: <b>Jan 2013 – Okt 2022</b>", "sand"), ("<b>3</b> destinasi · <b>30</b> objek wisata", ""),
     *filter_chips()],
)
if empty_guard(m):
    st.stop()

# --- KPI -------------------------------------------------------------------
n, n_user = len(m), m.UserId.nunique()
r_mean, p_high = m.Rating.mean(), (m.Rating >= 4).mean() * 100
p_dom = (m.Origin == "Domestik").mean() * 100
n_ctry = m.loc[m.Country != "Unclassified", "Country"].nunique()
base_mean, base_high = full.Rating.mean(), (full.Rating >= 4).mean() * 100


def delta(v, base, fmt):
    if not is_filtered():
        return None
    diff = v - base
    if abs(diff) < 1e-9:
        return ("sama dengan seluruh data", "flat")
    return (f"{'▲' if diff > 0 else '▼'} {fmt.format(abs(diff))} vs seluruh data", "up" if diff > 0 else "down")


cols = st.columns(6, gap="small")
with cols[0]:
    T.kpi("Ulasan tercatat", f"{n:,}", f"Transaksi bersih ({n / len(full):.0%} dari total)" if is_filtered()
          else f"Setelah {b['n_dup_removed']:,} kandidat duplikat dihapus", "review")
with cols[1]:
    T.kpi("Wisatawan unik", f"{n_user:,}", f"Rata-rata {n / n_user:.2f} ulasan per wisatawan", "users")
with cols[2]:
    T.kpi("Rata-rata rating", f"{r_mean:.2f}<small> / 5</small>", "Median rating 4 (skala 1–5)", "star",
          delta(r_mean, base_mean, "{:.2f}"))
with cols[3]:
    T.kpi("Rating tinggi (4–5)", f"{p_high:.1f}<small>%</small>", "Proporsi wisatawan yang puas", "thumb",
          delta(p_high, base_high, "{:.1f} poin"))
with cols[4]:
    T.kpi("Wisatawan domestik", f"{p_dom:.1f}<small>%</small>", "Asal Indonesia; sisanya mayoritas mancanegara", "home")
with cols[5]:
    T.kpi("Negara asal", f"{n_ctry}", "Negara teridentifikasi (tanpa Unclassified)", "globe")

T.spacer(18)

# --- Perbandingan destinasi ------------------------------------------------
ds = destination_summary(m)
c1, c2 = st.columns([1.05, 1], gap="medium")
with c1, T.card():
    fig = go.Figure()
    fig.add_bar(x=ds.Destination, y=ds.n_review, name="Ulasan", marker_color=[T.DEST_COLORS[d] for d in ds.Destination],
                text=[f"{v:,}<br><span style='font-size:11px'>{v / ds.n_review.sum():.1%}</span>" for v in ds.n_review],
                textposition="outside", cliponaxis=False,
                customdata=ds[["n_user", "n_attraction"]],
                hovertemplate="<b>%{x}</b><br>Ulasan: %{y:,}<br>Wisatawan unik: %{customdata[0]:,}"
                              "<br>Objek wisata: %{customdata[1]}<extra></extra>")
    fig.add_scatter(x=ds.Destination, y=ds.rating_mean, name="Rata-rata rating", yaxis="y2", mode="markers+text",
                    marker=dict(size=16, color="white", line=dict(width=3, color=C["accent"])),
                    text=[f"★ {v:.2f}" for v in ds.rating_mean], textposition="top center",
                    textfont=dict(color=C["accent"], size=13, family="Plus Jakarta Sans"),
                    hovertemplate="<b>%{x}</b><br>Rata-rata rating: %{y:.2f}<extra></extra>")
    fig.update_layout(title="Bali mendominasi volume ulasan, tetapi Malang paling dipuaskan",
                      yaxis=dict(title="Jumlah ulasan", range=[0, ds.n_review.max() * 1.22]),
                      yaxis2=dict(overlaying="y", side="right", range=[1, 5.4], title="Rata-rata rating", tickvals=[1, 2, 3, 4, 5],
                                  showgrid=False, tickfont=dict(color=C["accent"])),
                      bargap=0.45)
    T.show(fig, 380)

with c2, T.card():
    rd = (pd.crosstab(m.Destination, m.Rating, normalize="index") * 100).reindex(columns=range(1, 6), fill_value=0)
    rd = rd.reindex([d for d in DESTINATIONS if d in rd.index])
    fig = go.Figure()
    for r in range(1, 6):
        fig.add_bar(y=rd.index, x=rd[r], name=f"★{r}", orientation="h", marker_color=T.RATING_COLORS[r],
                    text=[f"{v:.0f}%" if v >= 6 else "" for v in rd[r]], textposition="inside",
                    insidetextfont=dict(color="white" if r in (1, 4, 5) else C["text"], size=11),
                    hovertemplate=f"<b>%{{y}}</b><br>Rating {r}: %{{x:.1f}}%<extra></extra>")
    fig.update_layout(barmode="stack", title="Komposisi rating per destinasi",
                      xaxis=dict(title="Proporsi ulasan (%)", range=[0, 100]),
                      yaxis=dict(autorange="reversed"), legend=dict(traceorder="normal"), bargap=0.4)
    T.show(fig, 380)

# --- Tren waktu -----------------------------------------------------------
with T.card():
    ts = m.groupby("Date").agg(n=("Rating", "size"), r=("Rating", "mean")).reset_index()
    fig = go.Figure()
    fig.add_scatter(x=ts.Date, y=ts.n, mode="lines", fill="tozeroy", line=dict(color=C["primary_2"], width=2),
                    fillcolor="rgba(124,196,228,0.28)", name="Ulasan per bulan",
                    customdata=ts.r, hovertemplate="%{x|%b %Y}<br>Ulasan: %{y:,}<br>Rata-rata rating: %{customdata:.2f}<extra></extra>")
    fig.add_vline(x=pd.Timestamp("2020-03-01").timestamp() * 1000, line=dict(color=C["warning"], dash="dash", width=2))
    fig.add_annotation(x=pd.Timestamp("2020-03-01"), y=ts.n.max() * 0.85 if len(ts) else 1, text="Maret 2020 · awal pandemi",
                       showarrow=False, xanchor="left", xshift=8, font=dict(color="#A86F12", size=12))
    peak = ts.loc[ts.n.idxmax()]
    fig.add_annotation(x=peak.Date, y=peak.n, text=f"Puncak {peak.Date:%b %Y}: {peak.n:,}", showarrow=True,
                       arrowhead=0, ay=-30, ax=30, font=dict(size=11, color=C["text_2"]))
    fig.update_layout(title="Volume ulasan memuncak pada 2016 lalu runtuh sejak pandemi",
                      yaxis_title="Jumlah ulasan", showlegend=False,
                      xaxis=dict(rangeslider=dict(visible=False), rangeselector=dict(
                          buttons=[dict(count=3, label="3 th", step="year", stepmode="backward"),
                                   dict(count=5, label="5 th", step="year", stepmode="backward"),
                                   dict(step="all", label="Semua")],
                          bgcolor=C["bg"], activecolor=C["accent_soft"], font=dict(size=11))))
    T.show(fig, 330)

# --- Temuan utama (dari data penuh, sesuai notebook) ----------------------
T.spacer(6)
T.section("Temuan utama", "Dihitung dari seluruh data bersih (49.208 ulasan), sesuai hasil notebook — tidak berubah oleh filter.")
fds = destination_summary(full).set_index("Destination")
chi = chi_square_tests()
era_pre = (full.Era == "Pra-pandemi").mean() * 100
i1, i2, i3, i4 = st.columns(4, gap="small")
with i1:
    T.insight("Volume", f"Bali menyumbang {fds.loc['Bali', 'n_review'] / len(full):.1%} ulasan",
              f"{fds.loc['Bali', 'n_user']:,} wisatawan unik, sekitar {fds.loc['Bali', 'n_user'] / fds.loc['Yogyakarta', 'n_user']:.0f}× Yogyakarta. Volume ini mencerminkan "
              "cakupan ulasan di TripAdvisor, bukan jumlah kunjungan aktual.", "navy")
with i2:
    T.insight("Kepuasan", f"Malang tertinggi ({fds.loc['Malang', 'rating_mean']:.2f}), Yogyakarta terendah ({fds.loc['Yogyakarta', 'rating_mean']:.2f})",
              f"{fds.loc['Yogyakarta', 'pct_rating_low']:.1f}% ulasan Yogyakarta ber-rating 1–2, hampir 3× lipat Malang "
              f"({fds.loc['Malang', 'pct_rating_low']:.1f}%).")
with i3:
    T.insight("Segmentasi", "Asal wisatawan paling membedakan destinasi",
              f"Uji chi-square signifikan untuk VisitMode (V = {chi['mode']['v']:.3f}) dan asal wisatawan "
              f"(V = {chi['origin']['v']:.3f}); keduanya berkekuatan lemah. Malang satu-satunya destinasi mayoritas domestik.", "sand")
with i4:
    T.insight("Waktu", f"{era_pre:.1f}% ulasan berasal dari era pra-pandemi",
              "Hanya 372 ulasan tercatat pada periode pandemi dan pemulihan, sehingga perbandingan antar-era "
              "perlu dibaca dengan hati-hati.", "warn")

T.footer()
