import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import theme as T
from analysis import (DESTINATIONS, GROUP_ORDER, MODES, NOTEBOOK_EVAL, NOTEBOOK_ODDS, NOTEBOOK_SPLIT,
                      affinity_index, association_results, build_master, model_results, performance_matrix)

C = T.C
m = build_master()["master"]

T.page_header(
    "Analisis Lanjutan & Pemodelan",
    "Performa objek, preferensi segmen, pola kunjungan, dan faktor rating",
    "Empat metode lanjutan dari notebook: Destination Performance Matrix, Affinity Index, Association Rules (Apriori), "
    "serta Regresi Logistik Biner vs KNN. Hasil dihitung pada seluruh data bersih dan tidak dipengaruhi filter global.",
    [("Hasil notebook · data penuh", "teal"), ("<b>4</b> metode", "")],
)

tab1, tab2, tab3, tab4 = st.tabs(["Matriks Performa Objek", "Affinity Index Segmen", "Association Rules", "Model Prediktif Rating"])

# ===========================================================================
with tab1:
    pm = performance_matrix()
    d = pm["dest"]
    T.spacer(6)
    a, bb, cc = st.columns([1.6, 1, 1])
    mode_q = a.radio("Ambang kuadran", ["Median global (notebook)", "Median per wilayah (koreksi)"], horizontal=True, key="pm_mode")
    logx = bb.toggle("Sumbu X logaritmik", value=True, key="pm_log")
    sel = cc.multiselect("Destinasi", DESTINATIONS, default=DESTINATIONS, key="pm_dest")
    grp_col = "Performance_Group" if mode_q.startswith("Median global") else "Regional_Group"

    c1, c2 = st.columns([2.1, 1], gap="medium")
    with c1, T.card():
        dd = d[d.Destination.isin(sel)]
        if grp_col == "Performance_Group":
            fig = go.Figure()
            for g in GROUP_ORDER:
                s = dd[dd[grp_col] == g]
                fig.add_scatter(x=s.n_review, y=s.rating_mean, mode="markers", name=g,
                                marker=dict(size=np.sqrt(s.n_user) / 2.2 + 9, color=T.GROUP_COLORS[g], opacity=0.85,
                                            line=dict(color="white", width=1.2)),
                                customdata=s[["Attraction", "Destination", "AttractionType", "n_user", "pct_rating_low"]],
                                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}"
                                              "<br>Ulasan: %{x:,}<br>Rating: %{y:.2f}<br>Wisatawan: %{customdata[3]:,}"
                                              "<br>% rating 1–2: %{customdata[4]:.1f}%<extra></extra>")
            for _, r in dd.iterrows():
                fig.add_annotation(x=np.log10(r.n_review) if logx else r.n_review, y=r.rating_mean, text=r.Attraction,
                                   showarrow=False, yshift=11, font=dict(size=9, color=C["text_2"]))
            fig.add_vline(x=pm["median_pop"], line=dict(color="#98A2B3", dash="dash"))
            fig.add_hline(y=pm["median_rating"], line=dict(color="#98A2B3", dash="dash"))
            fig.update_layout(title="Destination Performance Matrix — 30 objek wisata",
                              xaxis=dict(title="Popularitas (jumlah ulasan)", type="log" if logx else "linear"),
                              yaxis=dict(title="Rata-rata rating", range=[3.3, 4.85]))
            T.show(fig, 560)
            st.caption(f"Garis putus-putus = median global: {pm['median_pop']:,.1f} ulasan dan rating {pm['median_rating']:.3f}. "
                       "Ukuran titik ∝ jumlah wisatawan unik.")
        else:
            dests = [x for x in DESTINATIONS if x in sel] or DESTINATIONS
            fig = make_subplots(rows=1, cols=len(dests), subplot_titles=dests, shared_yaxes=True, horizontal_spacing=0.05)
            for i, dest in enumerate(dests, 1):
                s0 = d[d.Destination == dest]
                for g in GROUP_ORDER:
                    s = s0[s0[grp_col] == g]
                    fig.add_scatter(x=s.n_review, y=s.rating_mean, mode="markers+text", name=g, legendgroup=g,
                                    showlegend=(i == 1), text=s.Attraction, textposition="top center",
                                    textfont=dict(size=8.5, color=C["text_2"]),
                                    marker=dict(size=11, color=T.GROUP_COLORS[g], line=dict(color="white", width=1)),
                                    hovertemplate="<b>%{text}</b><br>Ulasan: %{x:,}<br>Rating: %{y:.2f}<extra></extra>",
                                    row=1, col=i)
                fig.add_vline(x=s0.Regional_Median_Review.iloc[0], line=dict(color="#98A2B3", dash="dash"), row=1, col=i)
                fig.add_hline(y=s0.Regional_Median_Rating.iloc[0], line=dict(color="#98A2B3", dash="dash"), row=1, col=i)
                fig.update_xaxes(type="log" if logx else "linear", title="Ulasan", row=1, col=i)
            fig.update_yaxes(title="Rata-rata rating", range=[3.3, 4.85], row=1, col=1)
            fig.update_layout(title="Matriks performa relatif dengan median masing-masing wilayah", legend=dict(y=1.12))
            T.show(fig, 560)
    with c2:
        ct = pd.crosstab(d.Destination, d[grp_col]).reindex(index=DESTINATIONS, columns=GROUP_ORDER, fill_value=0)
        with T.card():
            fig = go.Figure()
            for g in GROUP_ORDER:
                fig.add_bar(y=ct.index, x=ct[g], name=g, orientation="h", marker_color=T.GROUP_COLORS[g],
                            text=[v if v else "" for v in ct[g]], textposition="inside", insidetextfont=dict(color="white"),
                            hovertemplate=f"<b>%{{y}}</b><br>{g}: %{{x}} objek<extra></extra>")
            fig.update_layout(barmode="stack", title="Jumlah objek per kelompok", showlegend=False,
                              yaxis=dict(autorange="reversed"), xaxis=dict(title="Objek wisata", dtick=2), bargap=0.35)
            T.show(fig, 250)
        T.spacer(8)
        T.insight("Cara membaca", "Empat kuadran prioritas",
                  "<b>Star</b>: populer & dinilai tinggi — pertahankan.<br><b>Hidden Gem</b>: dinilai tinggi tetapi belum populer — promosikan."
                  "<br><b>Needs Improvement</b>: populer tetapi rating di bawah median — perbaiki layanan.<br><b>Lower Priority</b>: keduanya rendah.", "soft")
    if grp_col == "Regional_Group":
        T.insight("Catatan metodologis", "Mengapa ada versi koreksi?",
                  "Di notebook (sel 81 & 85), fungsi <code>classify_performance</code> menerima argumen <code>pop_cut</code> dan "
                  "<code>rating_cut</code> tetapi tetap memakai median global. Akibatnya “Matriks per Wilayah” di notebook "
                  "identik dengan matriks global (Bali 6 Star / 4 Needs Improvement; Malang 1/4/0/5; Yogyakarta 1/3/3/3). "
                  "Versi ini memakai median tiap wilayah sesuai maksud analisis. Pertimbangkan memperbarui notebook bila ingin memakainya.", "warn")
    with st.expander("Tabel lengkap 30 objek wisata"):
        show = d[["Attraction", "Destination", "AttractionType", "n_review", "n_user", "rating_mean", "ci95_low",
                  "ci95_high", "pct_rating_low", "Performance_Group", "Regional_Group"]].sort_values(["Destination", "n_review"], ascending=[True, False])
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "rating_mean": st.column_config.NumberColumn("Rating", format="%.2f"),
            "ci95_low": st.column_config.NumberColumn("CI bawah", format="%.2f"),
            "ci95_high": st.column_config.NumberColumn("CI atas", format="%.2f"),
            "pct_rating_low": st.column_config.NumberColumn("% rating 1–2", format="%.1f%%"),
            "Performance_Group": "Kelompok (global, notebook)", "Regional_Group": "Kelompok (per wilayah, koreksi)"})
        st.download_button("Unduh tabel matriks performa (CSV)", show.to_csv(index=False).encode(), "matriks_performa.csv", "text/csv")

# ===========================================================================
with tab2:
    T.spacer(6)
    a, _ = st.columns([1, 2])
    kota = a.selectbox("Destinasi", DESTINATIONS, key="aff_dest")
    aff, cnt = affinity_index(m, kota)
    aff = aff.loc[cnt.sum(axis=1).sort_values().index]
    cnt = cnt.reindex(index=aff.index, columns=aff.columns)
    c1, c2 = st.columns([2, 1], gap="medium")
    with c1, T.card():
        zmax = max(2.0, float(np.nanmax(aff.values)))
        fig = go.Figure(go.Heatmap(
            z=aff.values, x=aff.columns, y=aff.index, zmid=1, zmin=0, zmax=zmax,
            colorscale=[[0, C["warning"]], [1 / zmax, "#FFFFFF"], [1, C["primary"]]], xgap=3, ygap=3,
            text=aff.map(lambda v: f"{v:.2f}").values, texttemplate="%{text}", customdata=cnt.values,
            colorbar=dict(title="Affinity", thickness=10),
            hovertemplate="<b>%{y}</b> · %{x}<br>Affinity: %{z:.2f}<br>Ulasan segmen: %{customdata:,}<extra></extra>"))
        fig.update_layout(title=f"Preferensi relatif segmen (Affinity Index) — {kota}", plot_bgcolor="white",
                          xaxis=dict(side="top", title=""), yaxis=dict(title=""))
        T.show(fig, 470)
        st.caption("Affinity = proporsi segmen di objek ÷ proporsi segmen di seluruh wilayah. 1,0 = sama dengan rata-rata wilayah; "
                   "> 1 = segmen lebih tertarik ke objek ini. Objek diurutkan dari volume ulasan terbesar (bawah) ke terkecil.")
    with c2:
        stack = aff.stack().rename("aff").reset_index()
        stack.columns = ["Attraction", "VisitMode", "aff"]
        stack["n"] = [cnt.loc[a_, b_] for a_, b_ in zip(stack.Attraction, stack.VisitMode)]
        top = stack[stack.n >= 10].sort_values("aff", ascending=False).head(4)
        T.insight("Afinitas tertinggi", f"Pasangan objek–segmen terkuat di {kota}",
                  "<br>".join(f"<b>{r.VisitMode}</b> → {T.esc(r.Attraction)}: <b>{r.aff:.2f}×</b> (n={r.n})" for r in top.itertuples()),
                  "navy")
        T.spacer(8)
        low = stack[stack.n >= 10].sort_values("aff").head(3)
        T.insight("Afinitas terendah", "Segmen yang kurang tertarik",
                  "<br>".join(f"<b>{r.VisitMode}</b> → {T.esc(r.Attraction)}: {r.aff:.2f}× (n={r.n})" for r in low.itertuples()), "sand")
        st.caption("Hanya pasangan dengan ≥ 10 ulasan yang ditampilkan agar tidak didominasi sampel sangat kecil.")

# ===========================================================================
with tab3:
    ar = association_results()
    T.spacer(6)
    k1, k2, k3 = st.columns(3)
    with k1:
        T.kpi("Basket Bali", f"{ar['baskets']['Bali']:,}", "Wisatawan dengan ≥ 2 objek berbeda", "users")
    with k2:
        T.kpi("Basket Malang", f"{ar['baskets']['Malang']:,}", "Wisatawan dengan ≥ 2 objek berbeda", "users")
    with k3:
        T.kpi("Basket Yogyakarta", f"{ar['baskets']['Yogyakarta']:,}", "Tidak ada wisatawan yang mengulas ≥ 2 objek; rules tidak dapat dibentuk", "users")
    T.spacer(12)
    sub1, sub2 = st.tabs(["Per wilayah (min. support 2%, maks. 3 item)", "Per segmen wisatawan (min. support 3%, 2 item)"])
    with sub1:
        c1, c2 = st.columns([1.1, 1], gap="medium")
        with c1, T.card():
            a, bb = st.columns(2)
            dsel = a.selectbox("Destinasi", ["Bali", "Malang"], key="ar_dest")
            topk = bb.slider("Top-N aturan (lift > 1)", 3, 15, 5, key="ar_k")
            r = ar["all"][(ar["all"].Destination == dsel) & (ar["all"].lift > 1)].head(topk).iloc[::-1]
            labels = [f"{a_} → {c_}" for a_, c_ in zip(r.Antecedents, r.Consequents)]
            fig = go.Figure(go.Bar(y=labels, x=r.lift, orientation="h",
                                   marker=dict(color=r.confidence, colorscale=[[0, C["sky"]], [1, C["primary"]]],
                                               colorbar=dict(title="Confidence", thickness=10)),
                                   text=[f"{v:.2f}" for v in r.lift], textposition="outside", cliponaxis=False,
                                   customdata=r[["support", "confidence"]],
                                   hovertemplate="<b>%{y}</b><br>Lift: %{x:.3f}<br>Support: %{customdata[0]:.3f}"
                                                 "<br>Confidence: %{customdata[1]:.3f}<extra></extra>"))
            fig.add_vline(x=1, line=dict(color="#98A2B3", dash="dot"))
            fig.update_layout(title=f"Aturan asosiasi teratas — {dsel}", xaxis_title="Lift",
                              yaxis=dict(tickfont=dict(size=10.5)), margin=dict(l=10, r=40))
            T.show(fig, max(320, 46 * len(r) + 100))
        with c2:
            T.insight("Kandidat bundling (notebook)", "Top-5 aturan per wilayah",
                      "<b>Bali:</b> Uluwatu Temple ↔ Tanah Lot Temple (lift 1,72; confidence 40%) — aturan terkuat dan simetris. "
                      "Kuta Beach → Waterbom Bali (lift 1,44).<br><b>Malang:</b> lift sangat tinggi (hingga 7,0) tetapi hanya dari "
                      "98 basket, sehingga support absolut sangat kecil (1 rule ≈ 2–4 wisatawan).", "navy")
            T.spacer(8)
            T.insight("Cara membaca", "Support · Confidence · Lift",
                      "<b>Support</b>: porsi wisatawan yang mengunjungi kombinasi. <b>Confidence</b>: peluang mengunjungi objek kanan "
                      "jika sudah mengunjungi objek kiri. <b>Lift > 1</b>: kombinasi terjadi lebih sering dari kebetulan.", "soft")
        st.dataframe(ar["top_region"], hide_index=True, width="stretch", column_config={
            "support": st.column_config.NumberColumn(format="%.3f"), "confidence": st.column_config.NumberColumn(format="%.3f"),
            "lift": st.column_config.NumberColumn(format="%.3f")})
    with sub2:
        a, bb, cc = st.columns(3)
        dsel2 = a.multiselect("Destinasi", ["Bali", "Malang"], default=["Bali", "Malang"], key="ar2_dest")
        msel = bb.multiselect("Segmen", MODES, default=MODES, key="ar2_seg")
        minlift = cc.slider("Lift minimum", 1.0, 5.0, 1.0, 0.1, key="ar2_lift")
        ts = ar["top_seg"]
        ts = ts[ts.Destination.isin(dsel2) & ts.Segmen.isin(msel) & (ts.lift >= minlift)]
        st.dataframe(ts, hide_index=True, width="stretch", column_config={
            "support": st.column_config.NumberColumn(format="%.3f"), "confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "lift": st.column_config.NumberColumn(format="%.3f")})
        st.caption(f"Top-3 aturan per kombinasi destinasi × segmen (VisitMode dominan wisatawan), {len(ts)} aturan ditampilkan. "
                   "Segmen dengan < 10 basket dilewati, sesuai notebook.")
        st.download_button("Unduh aturan per segmen (CSV)", ts.to_csv(index=False).encode(), "association_rules_segmen.csv", "text/csv")

# ===========================================================================
with tab4:
    T.spacer(6)
    c1, c2 = st.columns([1, 1.25], gap="medium")
    with c1:
        T.insight("Setup model (sel 102–103)", "Memprediksi peluang rating tinggi (4–5)",
                  "<b>Target:</b> HighRating = 1 jika rating ≥ 4, 0 jika 1–3.<br>"
                  "<b>Prediktor (one-hot):</b> Destination, VisitMode, Origin, AttractionType, VisitQuarter.<br>"
                  f"<b>Split:</b> StratifiedGroupKFold berbasis UserId (80:20) — latih {NOTEBOOK_SPLIT['n_train']:,} / uji {NOTEBOOK_SPLIT['n_test']:,} "
                  f"baris; proporsi kelas positif {NOTEBOOK_SPLIT['pos_train']:.2%} / {NOTEBOOK_SPLIT['pos_test']:.2%}.<br>"
                  "<b>Baseline kategori:</b> Bali · Couples · Internasional · Nature &amp; Wildlife Areas · Q3.<br>"
                  "<b>Model:</b> Regresi Logistik (class_weight = balanced) vs KNN (k = 15).", "soft")
    with c2, T.card():
        ev = NOTEBOOK_EVAL.melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
        fig = go.Figure()
        for name, col in zip(NOTEBOOK_EVAL.Model, [C["primary_2"], C["sand_dark"]]):
            s = ev[ev.Model == name]
            fig.add_bar(x=s.Metrik, y=s.Nilai, name=name, marker_color=col, text=[f"{v:.3f}" for v in s.Nilai],
                        textposition="outside", cliponaxis=False, hovertemplate=f"<b>{name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>")
        fig.update_layout(barmode="group", title="Performa pada data uji (output notebook)", yaxis=dict(range=[0, 1.08], title="Skor"))
        T.show(fig, 330)
    st.dataframe(NOTEBOOK_EVAL, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.4f") for k in NOTEBOOK_EVAL.columns[1:]})
    T.insight("Pemilihan model", "Regresi Logistik dipilih sebagai model interpretatif",
              "KNN unggul pada accuracy (0,78) dan recall (0,97) karena hampir selalu memprediksi kelas mayoritas (79% data ber-rating tinggi). "
              "ROC-AUC-nya justru lebih rendah (0,599 vs 0,664), artinya kemampuan membedakan puas vs kurang puas lebih lemah. "
              "Regresi Logistik dipilih karena AUC lebih baik <b>dan</b> koefisiennya dapat dibaca sebagai odds ratio. "
              "Meski begitu, AUC 0,66 tergolong lemah: kelima variabel ini hanya menjelaskan sebagian kecil variasi kepuasan.", "navy")

    T.spacer(14)
    with T.card():
        a, bb = st.columns([1.5, 1])
        vsel = a.multiselect("Tampilkan variabel", ["AttractionType", "Destination", "VisitMode", "Origin", "VisitQuarter"],
                             default=["AttractionType", "Destination", "VisitMode", "Origin", "VisitQuarter"], key="or_var")
        o = NOTEBOOK_ODDS[NOTEBOOK_ODDS.Variabel.isin(vsel)].sort_values("Odds_Ratio")
        colors = [C["primary_2"] if v > 1.05 else (C["warning"] if v < 0.95 else "#B8BEC8") for v in o.Odds_Ratio]
        fig = go.Figure()
        fig.add_bar(y=o.Fitur.str.replace("_", " · ", n=1), x=np.log(o.Odds_Ratio), base=0, orientation="h", marker_color=colors,
                    text=[f"{v:.2f}×" for v in o.Odds_Ratio], textposition="outside", cliponaxis=False,
                    customdata=o[["Odds_Ratio", "Koefisien_Logit"]],
                    hovertemplate="<b>%{y}</b><br>Odds ratio: %{customdata[0]:.3f}<br>Koefisien logit: %{customdata[1]:.3f}<extra></extra>")
        ticks = [0.25, 0.5, 1, 2, 4]
        fig.update_layout(title="Odds ratio peluang rating tinggi dibanding kategori baseline",
                          xaxis=dict(title="Odds ratio (skala log)", tickvals=np.log(ticks), ticktext=[f"{t}×" for t in ticks],
                                     range=[np.log(0.25), np.log(7)], zeroline=True, zerolinecolor=C["text_2"]),
                          yaxis=dict(tickfont=dict(size=10.5)), margin=dict(r=40))
        T.show(fig, max(340, 22 * len(o) + 110))
        st.caption("Biru = meningkatkan peluang rating tinggi (> 1); oranye = menurunkan (< 1); abu-abu = mendekati 1 (efek kecil). "
                   "Contoh: odds rating tinggi pada Caverns & Caves 4,67× dibanding Nature & Wildlife Areas, dengan variabel lain tetap.")
    T.spacer(10)
    i1, i2, i3 = st.columns(3, gap="small")
    with i1:
        T.insight("Faktor pendorong", "Jenis objek paling menentukan",
                  "Caverns & Caves (4,67×), Water Parks (3,54×), History Museums (2,17×), Ballets (1,89×). "
                  "Segmen Business (1,74×) dan wisatawan domestik (1,45×) juga cenderung memberi rating tinggi.")
    with i2:
        T.insight("Faktor penekan", "Pantai, air terjun, dan Yogyakarta",
                  "Beaches (0,39×), Waterfalls (0,40×), dan Historic Sites (0,57×) menurunkan peluang rating tinggi. "
                  "Destinasi Yogyakarta 0,34× dibanding Bali setelah mengontrol jenis objek.", "warn")
    with i3:
        T.insight("Efek kecil", "Musim dan jenis perjalanan non-Business",
                  "Kuartal kunjungan (0,93–1,00×) serta Friends, Family, dan Solo (0,97–1,06×) hampir tidak mengubah odds. "
                  "Musim liburan bukan pendorong kepuasan dalam data ini.", "sand")
    T.spacer(10)
    with st.expander("Keterbatasan interpretasi model"):
        st.markdown("""
- **Asosiasi, bukan kausalitas.** Odds ratio menunjukkan keterkaitan setelah mengontrol variabel lain, bukan sebab-akibat.
- **Kolinearitas Destination × AttractionType.** Banyak jenis objek hanya ada di satu destinasi (mis. Water Parks hanya Bali,
  Caverns & Caves hanya Yogyakarta). Efek destinasi dan jenis objek sulit dipisahkan, sehingga koefisien untuk kategori kecil
  bisa tidak stabil.
- **Kategori sampel kecil.** Spas (28), Speciality Museums (31), Neighborhoods (43), dan Caverns & Caves (129) memiliki
  ketidakpastian besar. Notebook tidak menampilkan p-value atau interval kepercayaan koefisien.
- **class_weight = balanced** menggeser ambang keputusan sehingga accuracy turun, tetapi kelas minoritas (rating 1–3) lebih terdeteksi.
""")
    with st.expander("Replikasi model di lingkungan dashboard (ROC & confusion matrix)"):
        res = model_results()
        st.caption(f"Model dilatih ulang dengan kode notebook yang sama. Karena perbedaan versi scikit-learn, split StratifiedGroupKFold "
                   f"sedikit berbeda (latih {res['n_train']:,} / uji {res['n_test']:,} vs {NOTEBOOK_SPLIT['n_train']:,} / {NOTEBOOK_SPLIT['n_test']:,} "
                   "di notebook), sehingga angka bisa berbeda sedikit. Angka resmi tetap mengikuti output notebook di atas.")
        st.dataframe(res["eval"], hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.4f") for k in res["eval"].columns[1:]})
        a, bb = st.columns([1.2, 1])
        with a:
            fig = go.Figure()
            for (name, (fpr, tpr)), col in zip(res["curves"].items(), [C["primary_2"], C["sand_dark"]]):
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=name, line=dict(color=col, width=2.5))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#B8BEC8", dash="dot"), showlegend=False, hoverinfo="skip")
            fig.update_layout(title="Kurva ROC (replikasi)", xaxis_title="False positive rate", yaxis_title="True positive rate")
            T.show(fig, 360)
        with bb:
            msel = st.radio("Confusion matrix", list(res["cms"]), horizontal=True, key="cm_sel")
            cm = res["cms"][msel]
            fig = go.Figure(go.Heatmap(z=cm, x=["Pred 0 (1–3)", "Pred 1 (4–5)"], y=["Aktual 0", "Aktual 1"], colorscale=T.SEQ,
                                       showscale=False, text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}",
                                       textfont=dict(size=15), xgap=4, ygap=4))
            fig.update_layout(title=f"Confusion matrix — {msel}", yaxis=dict(autorange="reversed"), plot_bgcolor="white")
            T.show(fig, 320)

T.footer()
