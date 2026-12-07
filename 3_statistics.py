import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency

import theme as T
from analysis import DESTINATIONS, MODES, build_master, chi_square_tests

C = T.C
m = build_master()["master"]
chi = chi_square_tests()
u = chi["users"]
ALPHA = 0.05

T.page_header(
    "Analisis Statistik",
    "Apakah karakteristik wisatawan berkaitan dengan destinasi yang dipilih?",
    "Uji independensi chi-square pada level wisatawan unik untuk menjawab rumusan masalah ketiga. "
    "Halaman ini menampilkan hasil notebook pada seluruh data, sehingga tidak dipengaruhi filter global.",
    [("Unit analisis: <b>{:,} wisatawan unik</b>".format(len(u)), ""), ("Taraf signifikansi: <b>α = 0,05</b>", "sand"),
     ("Hasil notebook · data penuh", "teal")],
)


def fmt_p(p):
    return "< 1 × 10⁻³⁰⁰" if p == 0 else (f"{p:.2e}" if p < 0.001 else f"{p:.4f}")


def strength(v):
    return "sangat lemah" if v < 0.1 else ("lemah" if v < 0.3 else ("sedang" if v < 0.5 else "kuat"))


def residual_heatmap(t, title, cols_order):
    r = t["std_resid"].reindex(index=DESTINATIONS)
    r = r[[c for c in cols_order if c in r.columns]]
    obs = t["observed"].reindex(index=DESTINATIONS)[r.columns]
    pct = obs.div(obs.sum(axis=1), axis=0) * 100
    lim = float(np.nanmax(np.abs(r.values)))
    fig = go.Figure(go.Heatmap(
        z=r.values, x=r.columns, y=r.index, zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, C["warning"]], [0.5, "#FFFFFF"], [1, C["primary_2"]]], xgap=3, ygap=3,
        text=[[f"<b>{p:.0f}%</b><br>{z:+.1f}" for p, z in zip(pr, zr)]
              for pr, zr in zip(pct.values, r.values)], texttemplate="%{text}",
        customdata=np.dstack([obs.values, t["expected"].reindex(index=DESTINATIONS)[r.columns].values]),
        colorbar=dict(title="Residual", thickness=10),
        hovertemplate="<b>%{y}</b> · %{x}<br>Observasi: %{customdata[0]:,}<br>Harapan: %{customdata[1]:,.1f}"
                      "<br>Residual terstandar: %{z:+.2f}<extra></extra>"))
    fig.update_layout(title=title, plot_bgcolor="white", xaxis=dict(side="bottom", tickangle=0), yaxis=dict(autorange="reversed"))
    return fig


def test_block(t, idx, purpose, var_a, var_b, h0, interpret, implication, cols_order, warn=None):
    sig = t["p"] < ALPHA
    with T.card():
        st.markdown(f'<span class="badge info">Uji {idx}</span> &nbsp;<span style="font-family:Plus Jakarta Sans,Inter,system-ui,sans-serif;'
                    f'font-weight:800;font-size:1.2rem">{t["name"]}</span>', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            st.markdown(f"**Tujuan.** {purpose}  \n**Variabel.** {var_a} × {var_b}  \n**Hipotesis.** {h0}")
            st.markdown(f"""<div class="stat-grid">
              <div class="stat"><div class="stat-l">χ² hitung</div><div class="stat-v">{t['chi2']:,.2f}</div></div>
              <div class="stat"><div class="stat-l">df</div><div class="stat-v">{t['dof']}</div></div>
              <div class="stat"><div class="stat-l">p-value</div><div class="stat-v">{fmt_p(t['p'])}</div></div>
              <div class="stat"><div class="stat-l">Cramér's V</div><div class="stat-v">{t['v']:.4f}</div></div>
              <div class="stat"><div class="stat-l">Min. harapan</div><div class="stat-v">{t['min_exp']:.2f}</div></div>
            </div>""", unsafe_allow_html=True)
            T.spacer(10)
            st.markdown(
                f'<span class="badge {"ok" if sig else "warn"}">Keputusan: {"Tolak H₀" if sig else "Gagal tolak H₀"}</span> '
                f'<span class="badge info">Kekuatan asosiasi: {strength(t["v"])}</span>'
                + (f' <span class="badge warn">Asumsi: {warn}</span>' if warn else ' <span class="badge ok">Asumsi frekuensi harapan terpenuhi</span>'),
                unsafe_allow_html=True)
            T.spacer(10)
            T.insight("Interpretasi", "Apa artinya?", interpret, "soft")
            T.spacer(8)
            T.insight("Implikasi", "Untuk strategi pariwisata", implication)
        with c2:
            T.show(residual_heatmap(t, "Komposisi % & residual terstandar", cols_order), 330)
            st.caption("Angka tebal = % wisatawan di destinasi tersebut; angka bawah = residual terstandar (pelengkap visual, dihitung dari "
                       "tabel uji yang sama): biru = lebih banyak dari yang diharapkan bila independen, oranye = lebih sedikit. "
                       "|r| > 2 menandakan sel yang berkontribusi besar pada χ².")
        with st.expander("Tabel kontingensi observasi & frekuensi harapan"):
            a, bb = st.columns(2)
            a.markdown("**Observasi**")
            a.dataframe(t["observed"], width="stretch")
            bb.markdown("**Frekuensi harapan**")
            bb.dataframe(t["expected"].round(2), width="stretch")


# ---------------------------------------------------------------------------
with st.expander("Metodologi: mengapa level wisatawan dan bagaimana membaca hasilnya", expanded=False):
    st.markdown("""
- **Unit analisis.** Satu wisatawan dapat memberi beberapa ulasan. Agar observasi saling bebas (asumsi chi-square), notebook
  meringkas data menjadi satu baris per `UserId` menggunakan modus: *Destinasi Utama*, *VisitMode Dominan*, dan *Origin Dominan*.
- **Uji chi-square independensi** menguji H₀: kedua variabel kategorik saling bebas. p-value < 0,05 → tolak H₀.
- **Cramér's V** mengukur kekuatan asosiasi (0 = tidak ada, 1 = sempurna). Dengan sampel sebesar ini, hampir semua uji akan
  signifikan, sehingga **V lebih penting untuk menilai relevansi praktis**. Acuan umum: < 0,1 sangat lemah; 0,1–0,3 lemah; 0,3–0,5 sedang.
- **Asumsi frekuensi harapan:** idealnya tidak ada sel dengan harapan < 1 dan maksimal 20% sel < 5.
""")

T.spacer(6)
t1 = chi["mode"]
test_block(
    t1, 1,
    "Menguji apakah jenis perjalanan wisatawan berkaitan dengan destinasi utama yang dikunjungi.",
    "Destinasi Utama (3 kategori)", "VisitMode Dominan (5 kategori)",
    "H₀: destinasi utama dan VisitMode saling bebas · H₁: keduanya berasosiasi.",
    f"p-value jauh di bawah 0,05 sehingga H₀ ditolak: <b>komposisi jenis perjalanan berbeda antar destinasi</b>. "
    f"Namun Cramér's V = {t1['v']:.3f} menunjukkan asosiasinya <b>lemah</b>. Pola terbesar: Bali lebih banyak Couples "
    "dari yang diharapkan, sedangkan Malang dan Yogyakarta lebih banyak Friends, Solo, dan Business.",
    "Segmen pasar berbeda per destinasi: paket romantis/pasangan relevan untuk Bali, sedangkan paket rombongan "
    "teman dan petualangan lebih relevan untuk Malang dan Yogyakarta. Karena asosiasinya lemah, segmen lain tetap penting.",
    MODES,
)

T.spacer(16)
t2 = chi["origin"]
test_block(
    t2, 2,
    "Menguji apakah asal wisatawan (domestik vs internasional) berkaitan dengan destinasi utama.",
    "Destinasi Utama (3 kategori)", "Origin Dominan (3 kategori)",
    "H₀: destinasi utama dan asal wisatawan saling bebas · H₁: keduanya berasosiasi.",
    f"H₀ ditolak (p ≈ 0). Cramér's V = {t2['v']:.3f}, <b>asosiasi terkuat di antara kedua uji</b> walau masih tergolong lemah. "
    "Malang satu-satunya destinasi dengan mayoritas wisatawan domestik, sedangkan Bali sangat didominasi wisatawan internasional.",
    "Strategi promosi perlu dibedakan: Bali bertumpu pada pasar mancanegara, sedangkan Malang berpeluang memperluas pasar "
    "internasional dari basis domestik yang kuat.",
    ["Internasional", "Domestik", "Tidak Diketahui"],
    warn=f"{t2['pct_exp_lt5']:.0f}% sel harapan < 5",
)

# Cek sensitivitas
T.spacer(10)
sub = u[u.Origin_Dominan != "Tidak Diketahui"]
tab = pd.crosstab(sub.Destination_Utama, sub.Origin_Dominan)
c2s, p2s, d2s, e2s = chi2_contingency(tab)
v2s = np.sqrt(c2s / (tab.to_numpy().sum() * min(np.array(tab.shape) - 1)))
n_unknown = int((u.Origin_Dominan == "Tidak Diketahui").sum())
T.insight(
    "Catatan asumsi · cek sensitivitas tambahan",
    "Kesimpulan uji 2 tetap sama setelah kategori kecil dikeluarkan",
    f"Kategori <i>Tidak Diketahui</i> hanya berisi {n_unknown} wisatawan sehingga frekuensi harapannya sangat kecil "
    f"(minimum {t2['min_exp']:.2f}). Ini melanggar aturan Cochran. Bila kategori tersebut dikeluarkan "
    f"(analisis tambahan di dashboard, bukan bagian notebook), hasilnya χ² = {c2s:,.2f}, df = {d2s}, p {fmt_p(p2s)}, "
    f"V = {v2s:.3f}, dengan frekuensi harapan minimum {e2s.min():.1f}. Kesimpulan tidak berubah.",
    "warn",
)

# ---------------------------------------------------------------------------
T.spacer(20)
T.section("Perbandingan deskriptif rating", "Rumusan masalah 4: karakteristik apa yang berkaitan dengan rating? (sel 65, 77 & 91 notebook)")
c1, c2 = st.columns([1, 1], gap="medium")
with c1, T.card():
    rs = m.pivot_table(index="Destination", columns="VisitMode", values="Rating", aggfunc="mean").reindex(DESTINATIONS)[MODES]
    cnt = m.pivot_table(index="Destination", columns="VisitMode", values="Rating", aggfunc="size").reindex(DESTINATIONS)[MODES]
    fig = go.Figure(go.Heatmap(
        z=rs.values, x=MODES, y=DESTINATIONS, colorscale=T.SEQ, zmin=3.7, zmax=4.55, xgap=3, ygap=3,
        text=rs.map(lambda v: f"{v:.2f}").values, texttemplate="%{text}", customdata=cnt.values,
        colorbar=dict(title="Rating", thickness=10),
        hovertemplate="<b>%{y}</b> · %{x}<br>Rata-rata rating: %{z:.2f}<br>n = %{customdata:,}<extra></extra>"))
    fig.update_layout(title="Rata-rata rating: destinasi × jenis perjalanan", plot_bgcolor="white",
                      yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
    T.show(fig, 320)
    st.caption("Business memberi rating tertinggi di ketiga destinasi; Couples di Yogyakarta terendah (3,82). "
               "Segmen Business kecil (n Malang = 30), sehingga perlu kehati-hatian.")
with c2, T.card():
    g = m.groupby("Destination").Rating.agg(["mean", "std", "size"]).reindex(DESTINATIONS)
    g["se"] = g["std"] / np.sqrt(g["size"])
    fig = go.Figure()
    for d in DESTINATIONS:
        fig.add_scatter(x=[g.loc[d, "mean"]], y=[d], mode="markers", name=d, showlegend=False,
                        marker=dict(size=16, color=T.DEST_COLORS[d]),
                        error_x=dict(type="data", array=[1.96 * g.loc[d, "se"]], color=T.DEST_COLORS[d], thickness=2.5, width=8),
                        hovertemplate=f"<b>{d}</b><br>Rata-rata: %{{x:.3f}}<br>CI 95%: ±{1.96 * g.loc[d, 'se']:.3f}"
                                      f"<br>SD: {g.loc[d, 'std']:.2f} · n = {g.loc[d, 'size']:,}<extra></extra>")
    fig.update_layout(title="Rata-rata rating destinasi dengan CI 95%", xaxis=dict(title="Rata-rata rating", range=[3.8, 4.5]),
                      yaxis=dict(autorange="reversed"))
    T.show(fig, 320)
    st.caption("Interval kepercayaan ketiga destinasi tidak saling tumpang tindih. Selisih ini deskriptif dan tidak "
               "menunjukkan penyebab perbedaan rating.")

T.footer()
