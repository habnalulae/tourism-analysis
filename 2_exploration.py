import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import theme as T
from analysis import DESTINATIONS, ERA_ORDER, MODES, build_master, destination_level, destination_summary
from filters import empty_guard, filter_chips, filtered_master

C = T.C
b = build_master()
m = filtered_master()

T.page_header(
    "Eksplorasi Data",
    "Karakteristik destinasi, objek wisata, dan wisatawan",
    "Eksplorasi distribusi variabel, komposisi kategori, pola waktu, dan kualitas data. Semua grafik bereaksi terhadap filter global.",
    filter_chips(),
)
if empty_guard(m):
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Destinasi & Objek", "Profil Wisatawan", "Waktu & Musim",
                                        "Distribusi Variabel", "Kualitas Data"])

# ===========================================================================
with tab1:
    ds = destination_summary(m)
    T.spacer(6)
    show = ds.rename(columns={"Destination": "Destinasi", "n_attraction": "Objek", "n_review": "Ulasan",
                              "n_user": "Wisatawan unik", "rating_mean": "Rata-rata rating",
                              "rating_median": "Median", "pct_rating5": "% Rating 5",
                              "pct_rating_low": "% Rating 1–2", "pct_high": "% Rating 4–5"})
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "Ulasan": st.column_config.NumberColumn(format="%d"),
        "Wisatawan unik": st.column_config.NumberColumn(format="%d"),
        "Rata-rata rating": st.column_config.ProgressColumn(format="%.2f", min_value=1, max_value=5),
        "Median": st.column_config.NumberColumn(format="%.0f"),
        "% Rating 5": st.column_config.NumberColumn(format="%.1f%%"),
        "% Rating 1–2": st.column_config.NumberColumn(format="%.1f%%"),
        "% Rating 4–5": st.column_config.NumberColumn(format="%.1f%%")})

    dl = destination_level(m)
    metric_opts = {"Jumlah ulasan": "n_review", "Rata-rata rating": "rating_mean",
                   "% rating rendah (1–2)": "pct_rating_low", "% rating 5": "pct_rating5",
                   "% wisatawan domestik": "pct_domestik"}
    T.spacer(8)
    c1, c2 = st.columns([1.15, 1], gap="medium")
    with c1, T.card():
        a, bb, cc = st.columns([1.4, 1, 1])
        metric_lbl = a.selectbox("Urutkan objek berdasarkan", list(metric_opts), key="ex_metric")
        top_n = bb.slider("Jumlah objek", 5, 30, 10, key="ex_topn")
        order = cc.radio("Urutan", ["Tertinggi", "Terendah"], horizontal=True, key="ex_order")
        col = metric_opts[metric_lbl]
        d = dl.sort_values(col, ascending=(order == "Terendah")).head(top_n).iloc[::-1]
        fmt = "{:,.0f}" if col == "n_review" else ("{:.2f}" if col == "rating_mean" else "{:.1f}%")
        fig = go.Figure(go.Bar(
            y=d.Attraction, x=d[col], orientation="h", marker_color=[T.DEST_COLORS[x] for x in d.Destination],
            text=[fmt.format(v) for v in d[col]], textposition="outside", cliponaxis=False,
            customdata=d[["Destination", "AttractionType", "n_review", "rating_mean"]],
            hovertemplate="<b>%{y}</b><br>%{customdata[0]} · %{customdata[1]}<br>Ulasan: %{customdata[2]:,}"
                          "<br>Rata-rata rating: %{customdata[3]:.2f}<extra></extra>"))
        fig.update_layout(title=f"{top_n} objek dengan {metric_lbl.lower()} {order.lower()}",
                          xaxis=dict(title=metric_lbl, range=[0, d[col].max() * 1.18]), margin=dict(l=10, r=30))
        T.show(fig, max(360, 26 * top_n + 110))
        st.caption("Warna batang: ■ Bali (navy) · ■ Malang (teal) · ■ Yogyakarta (sand).")

    with c2, T.card():
        d = dl[dl.n_review >= 2].sort_values("rating_mean")
        fig = go.Figure()
        for dest in DESTINATIONS:
            s = d[d.Destination == dest]
            if s.empty:
                continue
            fig.add_scatter(x=s.rating_mean, y=s.Attraction, mode="markers", name=dest,
                            marker=dict(color=T.DEST_COLORS[dest], size=9),
                            error_x=dict(type="data", symmetric=False, array=s.ci95_high - s.rating_mean,
                                         arrayminus=s.rating_mean - s.ci95_low, color=T.DEST_COLORS[dest], thickness=1.4, width=0),
                            customdata=s[["n_review", "ci95_low", "ci95_high"]],
                            hovertemplate="<b>%{y}</b><br>Rating: %{x:.2f}<br>CI 95%: %{customdata[1]:.2f} – %{customdata[2]:.2f}"
                                          "<br>n = %{customdata[0]:,}<extra></extra>")
        fig.add_vline(x=m.Rating.mean(), line=dict(color=C["text_2"], dash="dot"))
        fig.update_layout(title="Rata-rata rating per objek dengan interval kepercayaan 95%",
                          xaxis=dict(title="Rata-rata rating", range=[2.6, 5.05]),
                          yaxis=dict(categoryorder="array", categoryarray=list(d.Attraction), tickfont=dict(size=10.5)))
        T.show(fig, max(360, 26 * top_n + 110) + 90 if len(d) > 18 else 560)
        st.caption("Garis putus-putus = rata-rata keseluruhan. Interval lebar (mis. objek Malang) menandakan sampel kecil.")

    T.spacer(8)
    with T.card():
        a, _ = st.columns([1, 2])
        hm = a.radio("Nilai pada heatmap", ["Jumlah ulasan", "Rata-rata rating"], horizontal=True, key="ex_hm")
        ts = (m.groupby(["AttractionType", "Destination"])
              .agg(n=("Rating", "size"), r=("Rating", "mean")).reset_index())
        val = "n" if hm == "Jumlah ulasan" else "r"
        pv = ts.pivot(index="AttractionType", columns="Destination", values=val)
        pv = pv.reindex(columns=[d for d in DESTINATIONS if d in pv.columns])
        pv = pv.loc[pv.sum(axis=1).sort_values().index] if val == "n" else pv.loc[pv.mean(axis=1).sort_values().index]
        txt = pv.map(lambda v: "" if pd.isna(v) else (f"{v:,.0f}" if val == "n" else f"{v:.2f}"))
        fig = go.Figure(go.Heatmap(
            z=np.log10(pv.values) if val == "n" else pv.values, x=pv.columns, y=pv.index, text=txt.values,
            texttemplate="%{text}", colorscale=T.SEQ, showscale=False, xgap=3, ygap=3,
            zmin=None if val == "n" else 3.3, zmax=None if val == "n" else 4.8,
            customdata=pv.values, hovertemplate="<b>%{y}</b> · %{x}<br>" +
            ("Ulasan: %{customdata:,.0f}" if val == "n" else "Rata-rata rating: %{customdata:.2f}") + "<extra></extra>"))
        fig.update_layout(title=f"{hm} menurut jenis objek dan destinasi",
                          xaxis=dict(side="top", title=""), yaxis=dict(title=""), plot_bgcolor="white")
        T.show(fig, 560)
        st.caption("Sel kosong = jenis objek tidak ada di destinasi tersebut. Tiap destinasi memiliki portofolio jenis objek yang "
                   "hampir tidak tumpang tindih, sehingga perbandingan antar-destinasi sekaligus membandingkan jenis objek.")

# ===========================================================================
with tab2:
    T.spacer(6)
    c1, c2 = st.columns(2, gap="medium")
    with c1, T.card():
        du = m.drop_duplicates(["Destination", "UserId"])
        vo = (pd.crosstab(du.Destination, du.Origin, normalize="index") * 100)
        vo = vo.reindex([d for d in DESTINATIONS if d in vo.index])
        fig = go.Figure()
        for o in ["Internasional", "Domestik", "Tidak Diketahui"]:
            if o in vo.columns:
                fig.add_bar(y=vo.index, x=vo[o], name=o, orientation="h", marker_color=T.ORIGIN_COLORS[o],
                            text=[f"{v:.1f}%" if v >= 5 else "" for v in vo[o]], textposition="inside",
                            insidetextfont=dict(color="white"),
                            hovertemplate=f"<b>%{{y}}</b><br>{o}: %{{x:.1f}}%<extra></extra>")
        fig.update_layout(barmode="stack", title="Asal wisatawan unik per destinasi",
                          xaxis=dict(title="Proporsi wisatawan unik (%)", range=[0, 100]),
                          yaxis=dict(autorange="reversed"), bargap=0.4)
        T.show(fig, 340)
        st.caption("Satu wisatawan dihitung sekali per destinasi (sesuai sel 75 notebook).")
    with c2, T.card():
        vm = (pd.crosstab(m.Destination, m.VisitMode, normalize="index") * 100)
        vm = vm.reindex(index=[d for d in DESTINATIONS if d in vm.index], columns=[x for x in MODES if x in vm.columns])
        fig = go.Figure()
        for md in vm.columns:
            fig.add_bar(y=vm.index, x=vm[md], name=md, orientation="h", marker_color=T.MODE_COLORS[md],
                        text=[f"{v:.0f}%" if v >= 6 else "" for v in vm[md]], textposition="inside",
                        insidetextfont=dict(color="white"),
                        hovertemplate=f"<b>%{{y}}</b><br>{md}: %{{x:.1f}}%<extra></extra>")
        fig.update_layout(barmode="stack", title="Jenis perjalanan per destinasi",
                          xaxis=dict(title="Proporsi ulasan (%)", range=[0, 100]),
                          yaxis=dict(autorange="reversed"), bargap=0.4)
        T.show(fig, 340)
        st.caption("Bali didominasi Couples; Malang dan Yogyakarta didominasi Friends.")

    T.spacer(8)
    c1, c2 = st.columns([1, 1.1], gap="medium")
    with c1, T.card():
        mr = (pd.crosstab(m.VisitMode, m.Rating, normalize="index") * 100).reindex(columns=range(1, 6), fill_value=0)
        mr = mr.reindex([x for x in MODES if x in mr.index])
        fig = go.Figure()
        for r in range(1, 6):
            fig.add_bar(y=mr.index, x=mr[r], name=f"★{r}", orientation="h", marker_color=T.RATING_COLORS[r],
                        text=[f"{v:.0f}%" if v >= 7 else "" for v in mr[r]], textposition="inside",
                        insidetextfont=dict(color="white" if r in (1, 4, 5) else C["text"], size=11),
                        hovertemplate=f"<b>%{{y}}</b><br>Rating {r}: %{{x:.1f}}%<extra></extra>")
        fig.update_layout(barmode="stack", title="Komposisi rating menurut jenis perjalanan",
                          xaxis=dict(title="Proporsi (%)", range=[0, 100]), yaxis=dict(autorange="reversed"), bargap=0.35)
        T.show(fig, 360)
    with c2, T.card():
        a, bb = st.columns([1, 1])
        level = a.radio("Level geografis", ["Negara", "Benua"], horizontal=True, key="ex_geo")
        k = bb.slider("Tampilkan teratas", 5, 25, 12, key="ex_geo_n") if level == "Negara" else None
        colg = "Country" if level == "Negara" else "Continent"
        g = (m.groupby(colg).agg(n=("Rating", "size"), r=("Rating", "mean"), u=("UserId", "nunique"))
             .sort_values("n", ascending=False))
        if k:
            g = g.head(k)
        g = g.iloc[::-1]
        fig = go.Figure(go.Bar(y=g.index, x=g.n, orientation="h",
                               marker=dict(color=g.r, colorscale=[[0, C["warning"]], [0.5, C["sky"]], [1, C["primary"]]],
                                           cmin=3.6, cmax=4.5, colorbar=dict(title="Rating", thickness=10, len=0.6)),
                               customdata=np.c_[g.r, g.u],
                               hovertemplate="<b>%{y}</b><br>Ulasan: %{x:,}<br>Wisatawan: %{customdata[1]:,}"
                                             "<br>Rata-rata rating: %{customdata[0]:.2f}<extra></extra>"))
        fig.update_layout(title=f"Ulasan per {level.lower()} asal (warna = rata-rata rating)", xaxis_title="Jumlah ulasan")
        T.show(fig, 360 if level == "Benua" else max(360, 24 * len(g) + 90))

# ===========================================================================
with tab3:
    T.spacer(6)
    with T.card():
        a, bb = st.columns([1, 2])
        norm = a.toggle("Normalisasi per destinasi (indeks, puncak = 100)", value=True, key="ex_norm")
        yr = pd.crosstab(m.VisitYear, m.Destination)
        yr = yr.reindex(columns=[d for d in DESTINATIONS if d in yr.columns])
        if norm:
            yr = yr.div(yr.max()) * 100
        fig = go.Figure()
        for d in yr.columns:
            fig.add_scatter(x=yr.index, y=yr[d], name=d, mode="lines+markers", line=dict(color=T.DEST_COLORS[d], width=2.5),
                            marker=dict(size=7), hovertemplate=f"<b>{d}</b> · %{{x}}<br>" +
                            ("Indeks: %{y:.0f}" if norm else "Ulasan: %{y:,}") + "<extra></extra>")
        fig.add_vrect(x0=2019.85, x1=2021.5, fillcolor=C["cream"], line_width=0, layer="below")
        fig.add_annotation(x=2020.7, y=1, yref="paper", text="Pandemi", showarrow=False, font=dict(color="#8F6D2F", size=11))
        fig.update_layout(title="Riwayat ulasan tahunan per destinasi" + (" (dinormalisasi)" if norm else ""),
                          xaxis=dict(dtick=1, title="Tahun kunjungan"), yaxis_title="Indeks (puncak=100)" if norm else "Jumlah ulasan")
        T.show(fig, 360)
        st.caption("Normalisasi membuat pola ketiga destinasi bisa dibandingkan walau skala volumenya sangat berbeda.")

    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1, T.card():
        bl = (pd.crosstab(m.Destination, m.VisitMonth, normalize="index") * 100)
        bl = bl.reindex(index=[d for d in DESTINATIONS if d in bl.index], columns=range(1, 13), fill_value=0)
        months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        fig = go.Figure(go.Heatmap(z=bl.values, x=months, y=bl.index, colorscale=T.SEQ, xgap=3, ygap=3,
                                   text=bl.map(lambda v: f"{v:.1f}%").values, texttemplate="%{text}",
                                   colorbar=dict(title="%", thickness=10),
                                   hovertemplate="<b>%{y}</b> · %{x}<br>%{z:.1f}% ulasan destinasi<extra></extra>"))
        fig.update_layout(title="Musiman: proporsi bulan kunjungan dalam tiap destinasi", plot_bgcolor="white")
        T.show(fig, 300)
    with c2, T.card():
        es = (m.groupby("Era", observed=False)
              .agg(n=("Rating", "size"), u=("UserId", "nunique"), r=("Rating", "mean"),
                   h=("Rating", lambda s: (s >= 4).mean() * 100 if len(s) else np.nan)).reset_index())
        es["pct"] = es.n / es.n.sum() * 100
        es = es.rename(columns={"n": "Ulasan", "u": "Wisatawan", "r": "Rating", "h": "% Rating 4–5", "pct": "% Ulasan"})
        st.markdown("**Ringkasan per era**")
        st.dataframe(es, hide_index=True, width="stretch", column_config={
            "Rating": st.column_config.NumberColumn(format="%.2f"),
            "% Rating 4–5": st.column_config.NumberColumn(format="%.1f%%"),
            "% Ulasan": st.column_config.NumberColumn(format="%.2f%%")})
        st.caption("Pra-pandemi < Mar 2020 · Pandemi Mar 2020–Des 2021 · Pemulihan ≥ Jan 2022. "
                   "Rating pandemi/pemulihan tampak lebih tinggi, tetapi n sangat kecil sehingga tidak dapat digeneralisasi.")

# ===========================================================================
with tab4:
    T.spacer(6)
    VARS = {"Rating": "Rating", "Destinasi": "Destination", "Jenis perjalanan (VisitMode)": "VisitMode",
            "Asal wisatawan (Origin)": "Origin", "Benua": "Continent", "Jenis objek wisata": "AttractionType",
            "Era": "Era", "Kelompok rating": "Rating_Group", "Tahun kunjungan": "VisitYear",
            "Bulan kunjungan": "VisitMonth", "Kuartal kunjungan": "VisitQuarter"}
    with T.card():
        a, bb, cc = st.columns([1.2, 1.2, 1])
        v_lbl = a.selectbox("Variabel", list(VARS), key="dv_var")
        by_lbl = bb.selectbox("Bandingkan menurut", ["(tidak ada)", "Destinasi", "Jenis perjalanan (VisitMode)",
                                                      "Asal wisatawan (Origin)", "Kelompok rating"], key="dv_by")
        mode_v = cc.radio("Tampilan", ["Jumlah", "Persentase"], horizontal=True, key="dv_mode")
        v = VARS[v_lbl]
        by = None if by_lbl == "(tidak ada)" else VARS[by_lbl]
        if by == v:
            by = None
        d = m.copy()
        d[v] = d[v].astype(str)
        ordered = v in ("Rating", "VisitYear", "VisitMonth", "VisitQuarter", "Era", "Rating_Group")
        if by:
            ct = pd.crosstab(d[v], d[by])
            if mode_v == "Persentase":
                ct = ct.div(ct.sum(axis=0), axis=1) * 100
            long = ct.reset_index().melt(id_vars=v, var_name=by, value_name="nilai")
            cmap = {**T.DEST_COLORS, **T.MODE_COLORS, **T.ORIGIN_COLORS,
                    "Rendah (1-2)": C["danger"], "Sedang (3)": C["sand_dark"], "Tinggi (4-5)": C["primary_2"]}
            fig = px.bar(long, x=v, y="nilai", color=by, barmode="group", color_discrete_map=cmap)
        else:
            ct = d[v].value_counts()
            if mode_v == "Persentase":
                ct = ct / ct.sum() * 100
            long = ct.rename("nilai").reset_index()
            fig = px.bar(long, x=v, y="nilai", color_discrete_sequence=[C["primary_2"]])
            fig.update_traces(text=[f"{x:,.0f}" if mode_v == "Jumlah" else f"{x:.1f}%" for x in long.nilai],
                              textposition="outside", cliponaxis=False)
        if ordered:
            cats = sorted(d[v].unique(), key=lambda s: (ERA_ORDER.index(s) if s in ERA_ORDER else
                                                        (int(s) if s.isdigit() else s)))
            fig.update_xaxes(categoryorder="array", categoryarray=cats)
        else:
            fig.update_xaxes(categoryorder="total descending")
        title = f"Distribusi {v_lbl}" + (f" menurut {by_lbl}" if by else "")
        fig.update_layout(title=title, yaxis_title="Persentase (%)" if mode_v == "Persentase" else "Jumlah ulasan",
                          xaxis_title="", legend_title_text="")
        fig.update_traces(hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>" if mode_v == "Persentase" else "%{x}<br>%{y:,}<extra></extra>")
        T.show(fig, 440)
        if by and mode_v == "Persentase":
            st.caption(f"Persentase dihitung di dalam tiap kelompok {by_lbl.lower()} sehingga kelompok dengan ukuran berbeda dapat dibandingkan.")

    desc = m[["Rating", "VisitYear", "VisitMonth"]].describe().T.round(3)
    st.markdown("**Statistik deskriptif variabel numerik (subset terfilter)**")
    st.dataframe(desc, width="stretch")

# ===========================================================================
with tab5:
    T.spacer(6)
    T.insight("Temuan kualitas data", "Periode data tidak sesuai deskripsi dataset",
              f"Deskripsi menyebut Okt 2022 – Jan 2023, tetapi kunjungan aktual tercatat Jan 2013 – Okt 2022. "
              f"Hanya <b>{b['n_claim']} transaksi ({b['n_claim'] / b['n_full']:.3%})</b> berada pada periode yang diklaim. "
              "Periode Okt 2022 – Jan 2023 kemungkinan adalah waktu crawling, bukan waktu kunjungan.", "warn")
    T.spacer(10)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Struktur 9 tabel mentah**")
        st.dataframe(b["raw_shapes"], hide_index=True, width="stretch")
        st.markdown("**Missing value & duplikasi (tabel yang digunakan)**")
        st.dataframe(b["quality"], width="stretch")
    with c2:
        st.markdown("**Integritas relasi (foreign key)**")
        st.dataframe(b["fk"], hide_index=True, width="stretch")
        st.markdown("**Dampak penghapusan kandidat duplikasi**")
        st.dataframe(b["dedup_effect"].style.format({"Jumlah Transaksi": "{:,.0f}", "Rata-rata Rating": "{:.4f}",
                                                       "Rating Positif (%)": "{:.2f}"}), width="stretch")
    with st.expander("Langkah preprocessing yang dilakukan di notebook"):
        st.markdown(f"""
1. **Seleksi data** — tabel User hanya memakai `UserId`, `CountryId`, `ContenentId`; Region & City tidak digunakan.
2. **Validasi nilai** — rating di luar 1–5 dan bulan di luar 1–12: tidak ditemukan (0).
3. **Pembersihan Country** — `NIGERIA` → `Nigeria`; nilai `Asia`, `Europe`, `-` → `Unclassified`.
4. **Integrasi** — Transaction ⨝ User ⨝ Country ⨝ Continent ⨝ Item ⨝ Type ⨝ Mode: {b['n_full']:,} baris, tanpa penambahan/pengurangan.
5. **Deduplikasi** — kombinasi identik `UserId, AttractionId, VisitYear, VisitMonth, VisitModeId, Rating` dianggap kandidat duplikat;
   {b['n_dup_removed']:,} baris dihapus → {len(b['master']):,} baris. Statistik rating hampir tidak berubah (4,1577 → 4,1558).
6. **Feature engineering** — `Era` (Pra-pandemi/Pandemi/Pemulihan), `Origin` (Domestik/Internasional/Tidak Diketahui),
   `Destination` (dari `AttractionCityId`), `Rating_Group` (Rendah 1–2 / Sedang 3 / Tinggi 4–5), `HighRating`, `VisitQuarter`.
""")
    st.caption("Catatan konsistensi: negara Cyprus dan Unclassified terpetakan ke dua benua berbeda pada data sumber (sel 42 notebook).")

T.footer()
