import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from analysis import (DESTINATIONS, STRATEGY, action_lists, association_results, build_master, chi_square_tests,
                      destination_summary, performance_matrix)

C = T.C
b = build_master()
m = b["master"]
ds = destination_summary(m).set_index("Destination")
chi = chi_square_tests()
al = action_lists()

T.page_header(
    "Insight & Rekomendasi",
    "Apa yang perlu dilakukan untuk tiap destinasi?",
    "Rangkuman temuan dari seluruh analisis, diurutkan menurut kekuatan bukti dan relevansinya bagi strategi pengembangan "
    "pariwisata (rumusan masalah 5). Dihitung dari seluruh data bersih.",
    [("Hasil notebook · data penuh", "teal"), ("<b>6</b> temuan utama · <b>3</b> strategi wilayah", "")],
)

# ---------------------------------------------------------------------------
T.section("Temuan utama, diurutkan menurut kekuatan bukti")
findings = [
    ("Jenis objek wisata adalah faktor terkuat yang berkaitan dengan rating",
     "Dalam regresi logistik, odds rating tinggi berkisar dari 0,39× (Beaches) hingga 4,67× (Caverns & Caves) dibanding "
     "Nature & Wildlife Areas. Rentang ini jauh lebih lebar daripada efek musim (0,93–1,00×) atau jenis perjalanan non-Business.",
     [("Regresi logistik", "info"), ("ROC-AUC 0,664", "warn")]),
    ("Kepuasan berbeda nyata antar destinasi: Malang > Bali > Yogyakarta",
     f"Rata-rata {ds.loc['Malang', 'rating_mean']:.2f} vs {ds.loc['Bali', 'rating_mean']:.2f} vs {ds.loc['Yogyakarta', 'rating_mean']:.2f} "
     f"dengan CI 95% yang tidak tumpang tindih. Yogyakarta memiliki {ds.loc['Yogyakarta', 'pct_rating_low']:.1f}% ulasan rating 1–2, "
     "tertinggi dari ketiganya, dan tetap terendah setelah mengontrol jenis objek (OR 0,34× vs Bali).",
     [("Statistik deskriptif + CI", "info"), ("Konsisten di model", "ok")]),
    ("Pantai populer di Bali justru menjadi titik lemah kepuasan",
     "Kuta Beach (3,41; 52,8% rating tinggi), Seminyak (3,81), dan Sanur (3,97) termasuk Needs Improvement: banyak diulas, "
     "rating di bawah median. Beaches juga memiliki odds ratio terendah (0,39×).",
     [("Matriks performa", "info"), ("Odds ratio", "info")]),
    ("Asal wisatawan dan jenis perjalanan berasosiasi dengan destinasi, tetapi lemah",
     f"Chi-square signifikan untuk asal wisatawan (V = {chi['origin']['v']:.3f}) dan VisitMode (V = {chi['mode']['v']:.3f}). "
     "Malang satu-satunya destinasi mayoritas domestik (56,7%); Bali didominasi Couples, sedangkan Malang dan Yogyakarta didominasi Friends.",
     [("Chi-square", "info"), ("Efek lemah", "warn")]),
    ("Uluwatu Temple dan Tanah Lot Temple sering dikunjungi bersama",
     "Aturan asosiasi terkuat di Bali (lift 1,72; confidence 37–40%) dan konsisten muncul di segmen Couples, Family, Friends, "
     "dan Solo. Ini kandidat paling kuat untuk paket bundling.",
     [("Apriori · 7.414 basket", "info")]),
    ("Objek kecil dengan rating sangat tinggi berpotensi menjadi Hidden Gem",
     "Mount Semeru Volcano (4,70), Khayangan Reflexology & Massage (4,57), dan Jomblang Cave (4,50) memiliki rating ≥ 4,5 dengan "
     "10–150 ulasan. Sampelnya kecil, sehingga potensi ini perlu divalidasi.",
     [("Seleksi aturan notebook", "info"), ("Sampel kecil", "warn")]),
]
def badges(tags):
    return " ".join(f'<span class="badge {k}">{lbl}</span>' for lbl, k in tags)


with T.card():
    html = "".join(
        f'<div class="rank"><div class="rank-n">{i:02d}</div><div><div class="rank-t">{t}</div><div class="rank-b">{body}</div>'
        f'<div class="rank-e">{badges(tags)}</div></div></div>'
        for i, (t, body, tags) in enumerate(findings, 1))
    st.markdown(html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
T.spacer(18)
T.section("Strategi per destinasi", "Temuan kunci dan rekomendasi strategis mengikuti sel 108 notebook, dilengkapi angka pendukung.")
pm = performance_matrix()["dest"]
cols = st.columns(3, gap="medium")
for col, dest in zip(cols, DESTINATIONS):
    r = ds.loc[dest]
    sub = m[m.Destination == dest]
    top3 = (pm[pm.Destination == dest].sort_values("n_review", ascending=False).head(3))
    top3_html = ", ".join(f"{T.esc(a)} ({x:.2f})" for a, x in zip(top3.Attraction, top3.rating_mean))
    with col:
        st.markdown(f"""<div class="dest">
          <div class="dest-h"><div class="dest-dot" style="background:{T.DEST_COLORS[dest]}"></div><div class="dest-name">{dest}</div></div>
          <div class="dest-metrics">
            <div><div class="dm-v">{int(r.n_review):,}</div><div class="dm-l">ulasan</div></div>
            <div><div class="dm-v">{r.rating_mean:.2f}</div><div class="dm-l">rata-rata rating</div></div>
            <div><div class="dm-v">{r.pct_high:.1f}%</div><div class="dm-l">rating 4–5</div></div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <span class="badge info">Segmen dominan: {sub.VisitMode.mode()[0]}</span>
            <span class="badge info">Asal dominan: {sub.Origin.mode()[0]}</span></div>
          <div class="dest-k">Objek terpopuler</div><div class="dest-p">{top3_html}</div>
          <div class="dest-k">Temuan kunci</div><div class="dest-p">{STRATEGY[dest]['temuan']}</div>
          <div class="dest-k" style="color:{C['accent']}">Rekomendasi</div><div class="dest-p"><b>{STRATEGY[dest]['rekomendasi']}</b></div>
        </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
T.spacer(22)
T.section("Daftar aksi objek wisata", "Sel 110–112 notebook: prioritas perbaikan dan kandidat promosi.")
c1, c2 = st.columns([1.35, 1], gap="medium")
with c1, T.card():
    fx = al["fix"].sort_values("Mean_Rating", ascending=False)
    fig = go.Figure(go.Bar(
        y=fx.Attraction, x=fx.Mean_Rating, orientation="h",
        marker_color=[C["danger"] if v < 3.75 else C["warning"] for v in fx.Mean_Rating],
        text=[f"{v:.2f} · {p:.0f}% puas" for v, p in zip(fx.Mean_Rating, fx.Proporsi_HighRating)], textposition="outside",
        cliponaxis=False, customdata=fx[["Destination", "Jumlah_Ulasan", "AttractionType"]],
        hovertemplate="<b>%{y}</b><br>%{customdata[0]} · %{customdata[2]}<br>Rating: %{x:.2f}<br>Ulasan: %{customdata[1]:,}<extra></extra>"))
    fig.add_vline(x=m.Rating.mean(), line=dict(color=C["text_2"], dash="dot"))
    fig.update_layout(title="Prioritas perbaikan layanan & fasilitas (≥ 20 ulasan, rating < 3,95)",
                      xaxis=dict(title="Rata-rata rating", range=[3, 4.5]), margin=dict(r=60))
    T.show(fig, 380)
    st.caption("Merah = rating < 3,75 (prioritas tertinggi: Kuta Beach, Yogyakarta Palace, dan Malang City Square). Garis titik = rata-rata seluruh ulasan (4,16).")
with c2:
    with T.card():
        st.markdown("**Hidden Gem: potensi promosi** (10–150 ulasan, rating ≥ 4,5)")
        st.dataframe(al["gems"].rename(columns={"Destination": "Destinasi", "Attraction": "Objek", "AttractionType": "Jenis",
                                                "Jumlah_Ulasan": "Ulasan", "Mean_Rating": "Rating", "Proporsi_HighRating": "% puas"}),
                     hide_index=True, width="stretch",
                     column_config={"Rating": st.column_config.NumberColumn(format="%.2f"),
                                    "% puas": st.column_config.NumberColumn(format="%.1f%%")})
    T.spacer(8)
    T.insight("Bundling teratas", "Paket yang didukung data",
              "<b>Bali:</b> Uluwatu ↔ Tanah Lot (lift 1,72), Kuta Beach → Waterbom (lift 1,44; Family 1,31).<br>"
              "<b>Malang:</b> aturan yang melibatkan pantai selatan (Balekambang, Goa Cina, Sempu) dengan lift 3,5–7,0, tetapi hanya dari 98 basket.",
              "navy")

exp = pd.concat([al["fix"].assign(Kategori="Prioritas perbaikan"), al["gems"].assign(Kategori="Hidden Gem")])
st.download_button("Unduh daftar aksi (CSV)", exp.to_csv(index=False).encode(), "daftar_aksi_objek_wisata.csv", "text/csv")

# ---------------------------------------------------------------------------
T.spacer(22)
T.section("Kesimpulan & keterbatasan")
c1, c2 = st.columns(2, gap="medium")
with c1:
    T.insight("Kesimpulan akhir", "Kepuasan lebih ditentukan oleh “apa” yang dikunjungi daripada “siapa” yang berkunjung",
              "Ketiga destinasi memiliki profil berbeda: Bali unggul dalam skala dan pasar internasional, Malang dalam kepuasan "
              "dan pasar domestik, sedangkan Yogyakarta memerlukan perbaikan kualitas pengalaman. Jenis objek dan destinasi "
              "berkaitan paling kuat dengan rating, sementara karakteristik wisatawan dan musim berefek kecil. Strategi yang "
              "disarankan: perbaiki objek populer ber-rating rendah, kemas objek yang sering dikunjungi bersama, dan angkat Hidden Gem.",
              "navy")
with c2:
    T.insight("Keterbatasan", "Baca hasil dengan konteks berikut",
              "• Data adalah <b>ulasan TripAdvisor</b>, bukan jumlah kunjungan aktual; volume mencerminkan perilaku mengulas.<br>"
              "• Periode aktual <b>2013–2022</b>, bukan Okt 2022–Jan 2023 seperti deskripsi; 99,2% ulasan berasal dari era pra-pandemi.<br>"
              "• Sampel Malang (827 ulasan) dan beberapa objek kecil sehingga estimasinya kurang presisi.<br>"
              "• Semua hubungan bersifat <b>asosiatif</b>, bukan sebab-akibat; daya prediksi model terbatas (AUC 0,66).<br>"
              "• Uji chi-square asal wisatawan memiliki sel berfrekuensi harapan kecil; kesimpulannya tetap sama setelah dicek.<br>"
              "• Matriks “per wilayah” di notebook masih memakai median global (lihat halaman Analisis Lanjutan).", "warn")

T.footer()
