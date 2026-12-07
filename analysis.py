"""
Pipeline analisis yang mereplikasi notebook FP_ADS.ipynb secara langsung.
Semua angka di dashboard dihitung ulang dari dataset mentah dengan langkah
yang sama persis seperti di notebook (integrasi, deduplikasi, feature
engineering, uji chi-square, matriks performa, affinity index, association
rules, regresi logistik vs KNN).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chi2_contingency

DATA_DIR = Path(__file__).parent / "data"
TABLES = ["Transaction", "User", "Item", "Mode", "Type", "Continent", "Region", "Country", "City"]
DESTINATIONS = ["Bali", "Malang", "Yogyakarta"]
MODES = ["Couples", "Family", "Friends", "Solo", "Business"]
ERA_ORDER = ["Pra-pandemi", "Pandemi", "Pemulihan"]
DEDUP_KEYS = ["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitModeId", "Rating"]
GROUP_ORDER = ["Star Attraction", "Potential / Hidden Gem", "Needs Improvement", "Lower Priority"]


# ---------------------------------------------------------------------------
# 1. Load & integrasi
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat 9 tabel dataset Tourism…")
def load_raw() -> dict[str, pd.DataFrame]:
    return {name: pd.read_excel(DATA_DIR / f"{name}.xlsx") for name in TABLES}


@st.cache_data(show_spinner="Menjalankan preprocessing seperti di notebook…")
def build_master() -> dict:
    raw = load_raw()
    trans = raw["Transaction"].copy()
    user = raw["User"][["UserId", "CountryId", "ContenentId"]].copy()
    item = raw["Item"].copy()
    mode = raw["Mode"].copy()
    atype = raw["Type"].copy()
    continent = raw["Continent"].copy()
    country = raw["Country"][["CountryId", "Country"]].copy()

    # Ringkasan kualitas data per tabel (sebelum integrasi)
    used = {"Transaction": trans, "User": user, "Item": item, "Mode": mode,
            "Type": atype, "Continent": continent, "Country": country}
    quality = pd.DataFrame({
        "Jumlah Baris": [x.shape[0] for x in used.values()],
        "Jumlah Kolom": [x.shape[1] for x in used.values()],
        "Missing Value": [int(x.isna().sum().sum()) for x in used.values()],
        "Duplikasi": [int(x.duplicated().sum()) for x in used.values()],
    }, index=list(used.keys()))
    raw_shapes = pd.DataFrame({
        "Tabel": TABLES,
        "Baris": [raw[t].shape[0] for t in TABLES],
        "Kolom": [raw[t].shape[1] for t in TABLES],
    })

    # Pembersihan inkonsistensi Country
    country["Country_clean"] = country["Country"].astype(str).str.strip().replace({
        "NIGERIA": "Nigeria", "Asia": "Unclassified", "Europe": "Unclassified", "-": "Unclassified"})

    # Cek foreign key
    fk = [("Transaction.UserId → User", trans.UserId, user.UserId),
          ("Transaction.AttractionId → Item", trans.AttractionId, item.AttractionId),
          ("Transaction.VisitMode → Mode", trans.VisitMode, mode.VisitModeId),
          ("Item.AttractionTypeId → Type", item.AttractionTypeId, atype.AttractionTypeId),
          ("User.ContenentId → Continent", user.ContenentId, continent.ContenentId),
          ("User.CountryId → Country", user.CountryId, country.CountryId)]
    fk_df = pd.DataFrame([(n, len(c), int((~c.isin(p)).sum())) for n, c, p in fk],
                         columns=["Relasi", "Nilai FK dicek", "Orphan"])
    fk_df["Status"] = np.where(fk_df.Orphan == 0, "OK", "Masalah")

    # Integrasi
    user_data = (user.merge(country[["CountryId", "Country_clean"]], on="CountryId", how="left")
                     .merge(continent, on="ContenentId", how="left"))
    item_data = item.merge(atype, on="AttractionTypeId", how="left")
    df_merge = (trans.rename(columns={"VisitMode": "VisitModeId"})
                .merge(user_data, on="UserId", how="left")
                .merge(item_data, on="AttractionId", how="left")
                .merge(mode, on="VisitModeId", how="left")
                .rename(columns={"Country_clean": "Country", "Contenent": "Continent",
                                 "ContenentId": "ContinentId"}))

    n_full = len(df_merge)
    dup_mask = df_merge.duplicated(subset=DEDUP_KEYS, keep="first")
    dedup_effect = pd.DataFrame({
        "Jumlah Transaksi": [n_full, int((~dup_mask).sum())],
        "Rata-rata Rating": [df_merge.Rating.mean(), df_merge.loc[~dup_mask, "Rating"].mean()],
        "Rating Positif (%)": [(df_merge.Rating >= 4).mean() * 100,
                               (df_merge.loc[~dup_mask, "Rating"] >= 4).mean() * 100],
    }, index=["Data Awal", "Tanpa Kandidat Duplikasi"])

    yearly_full = df_merge.VisitYear.value_counts().sort_index()
    ym = pd.to_datetime(dict(year=df_merge.VisitYear, month=df_merge.VisitMonth, day=1))
    n_claim = int(((ym >= "2022-10-01") & (ym <= "2023-01-01")).sum())

    m = df_merge.loc[~dup_mask].copy()

    # Feature engineering
    m["Date"] = pd.to_datetime({"year": m["VisitYear"], "month": m["VisitMonth"], "day": 1})
    m["Era"] = np.select([m["Date"] < "2020-03-01", m["Date"] < "2022-01-01"],
                         ["Pra-pandemi", "Pandemi"], default="Pemulihan")
    m["Era"] = pd.Categorical(m["Era"], categories=ERA_ORDER, ordered=True)
    m["Origin"] = np.select([m["Country"] == "Indonesia",
                             m["Country"].isin(["Unclassified", "Asia", "Europe", "-"])],
                            ["Domestik", "Tidak Diketahui"], default="Internasional")
    m["Destination"] = m["AttractionCityId"].map({1: "Bali", 2: "Malang", 3: "Yogyakarta"})
    m["Rating_Group"] = pd.cut(m["Rating"], bins=[0, 2, 3, 5],
                               labels=["Rendah (1-2)", "Sedang (3)", "Tinggi (4-5)"]).astype(str)
    m["HighRating"] = (m["Rating"] >= 4).astype(int)
    m["VisitQuarter"] = "Q" + (((m["VisitMonth"] - 1) // 3) + 1).astype(str)
    for c in ["Country", "Continent", "Attraction", "AttractionAddress", "AttractionType", "VisitMode"]:
        m[c] = m[c].astype(str)
    m = m.reset_index(drop=True)

    return {
        "master": m,
        "n_full": n_full,
        "n_dup_removed": int(dup_mask.sum()),
        "quality": quality,
        "raw_shapes": raw_shapes,
        "fk": fk_df,
        "dedup_effect": dedup_effect,
        "yearly_full": yearly_full,
        "n_claim": n_claim,
        "n_countries": int(m.loc[m["Country"] != "Unclassified", "Country"].nunique()),
    }


# ---------------------------------------------------------------------------
# 2. Dataset turunan
# ---------------------------------------------------------------------------
def destination_level(m: pd.DataFrame) -> pd.DataFrame:
    """dest_df di notebook: performa per objek wisata + CI 95%."""
    if m.empty:
        return pd.DataFrame()
    d = (m.groupby(["AttractionId", "Attraction", "AttractionType", "Destination"])
         .agg(n_review=("Rating", "size"), rating_mean=("Rating", "mean"),
              rating_sd=("Rating", "std"),
              pct_rating5=("Rating", lambda s: (s == 5).mean() * 100),
              pct_rating_low=("Rating", lambda s: (s <= 2).mean() * 100),
              pct_high=("Rating", lambda s: (s >= 4).mean() * 100),
              pct_domestik=("Origin", lambda s: (s == "Domestik").mean() * 100),
              n_user=("UserId", "nunique"))
         .reset_index())
    d["se"] = d.rating_sd / np.sqrt(d.n_review)
    d["ci95_low"] = d.rating_mean - 1.96 * d.se
    d["ci95_high"] = d.rating_mean + 1.96 * d.se
    return d


def destination_summary(m: pd.DataFrame) -> pd.DataFrame:
    if m.empty:
        return pd.DataFrame()
    return (m.groupby("Destination")
            .agg(n_attraction=("AttractionId", "nunique"), n_review=("Rating", "size"),
                 n_user=("UserId", "nunique"), rating_mean=("Rating", "mean"),
                 rating_median=("Rating", "median"),
                 pct_rating5=("Rating", lambda s: (s == 5).mean() * 100),
                 pct_rating_low=("Rating", lambda s: (s <= 2).mean() * 100),
                 pct_high=("Rating", lambda s: (s >= 4).mean() * 100))
            .reindex([d for d in DESTINATIONS if d in m.Destination.unique()])
            .reset_index())


# ---------------------------------------------------------------------------
# 3. Destination performance matrix
# ---------------------------------------------------------------------------
def _classify(n, r, pop_cut, rating_cut):
    hp, hr = n >= pop_cut, r >= rating_cut
    if hp and hr:
        return "Star Attraction"
    if (not hp) and hr:
        return "Potential / Hidden Gem"
    if hp and (not hr):
        return "Needs Improvement"
    return "Lower Priority"


@st.cache_data(show_spinner="Menyusun matriks performa…")
def performance_matrix() -> dict:
    m = build_master()["master"]
    d = destination_level(m)
    med_pop, med_rat = d.n_review.median(), d.rating_mean.median()
    d["Performance_Group"] = [_classify(n, r, med_pop, med_rat) for n, r in zip(d.n_review, d.rating_mean)]
    # Versi median per wilayah (koreksi): fungsi classify_performance di notebook
    # mengabaikan argumen pop_cut/rating_cut sehingga matriks "per wilayah"
    # di notebook sebenarnya masih memakai median global.
    parts = []
    for dest, g in d.groupby("Destination"):
        g = g.copy()
        pc, rc = g.n_review.median(), g.rating_mean.median()
        g["Regional_Group"] = [_classify(n, r, pc, rc) for n, r in zip(g.n_review, g.rating_mean)]
        g["Regional_Median_Review"], g["Regional_Median_Rating"] = pc, rc
        parts.append(g)
    d = pd.concat(parts).sort_index()
    return {"dest": d, "median_pop": med_pop, "median_rating": med_rat}


# ---------------------------------------------------------------------------
# 4. Uji chi-square (level wisatawan)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Menghitung uji chi-square…")
def chi_square_tests() -> dict:
    m = build_master()["master"]
    u = (m.groupby("UserId")
         .agg(Destination_Utama=("Destination", lambda s: s.mode().iloc[0]),
              VisitMode_Dominan=("VisitMode", lambda s: s.mode().iloc[0]),
              Origin_Dominan=("Origin", lambda s: s.mode().iloc[0]))
         .reset_index())

    def test(a, b, name):
        tab = pd.crosstab(a, b)
        chi2, p, dof, exp = chi2_contingency(tab)
        n = tab.to_numpy().sum()
        r, c = tab.shape
        v = np.sqrt(chi2 / (n * min(r - 1, c - 1)))
        exp_df = pd.DataFrame(exp, index=tab.index, columns=tab.columns)
        return {"name": name, "chi2": chi2, "dof": dof, "p": p, "v": v, "min_exp": exp.min(),
                "pct_exp_lt5": (exp < 5).mean() * 100, "observed": tab, "expected": exp_df,
                "std_resid": (tab - exp_df) / np.sqrt(exp_df)}

    return {"users": u,
            "mode": test(u.Destination_Utama, u.VisitMode_Dominan, "Destinasi Utama vs VisitMode"),
            "origin": test(u.Destination_Utama, u.Origin_Dominan, "Destinasi Utama vs Asal Wisatawan")}


# ---------------------------------------------------------------------------
# 5. Affinity index
# ---------------------------------------------------------------------------
def affinity_index(m: pd.DataFrame, destination: str) -> pd.DataFrame:
    d = m[m.Destination == destination]
    tab = pd.crosstab(d["Attraction"], d["VisitMode"])
    prop_obj = tab.div(tab.sum(axis=1), axis=0)
    prop_city = d["VisitMode"].value_counts(normalize=True)
    aff = prop_obj.div(prop_city, axis=1)
    return aff[[c for c in MODES if c in aff.columns]], tab


# ---------------------------------------------------------------------------
# 6. Association rules (Apriori)
# ---------------------------------------------------------------------------
def _rules_for(df_part, min_support, max_len, min_basket):
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    baskets = df_part.groupby("UserId")["Attraction"].apply(lambda x: sorted(set(x.dropna().astype(str))))
    baskets = baskets[baskets.apply(len) >= 2]
    n_b = len(baskets)
    if n_b < min_basket:
        return None, n_b
    te = TransactionEncoder()
    mat = pd.DataFrame(te.fit(baskets.tolist()).transform(baskets.tolist()), columns=te.columns_)
    items = apriori(mat, min_support=min_support, use_colnames=True, max_len=max_len)
    if items.empty:
        return None, n_b
    rules = association_rules(items, metric="confidence", min_threshold=0.30)
    if rules.empty:
        return None, n_b
    rules["Antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["Consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    return rules[["Antecedents", "Consequents", "support", "confidence", "lift"]], n_b


@st.cache_data(show_spinner="Menjalankan Apriori…")
def association_results() -> dict:
    m = build_master()["master"]
    all_rules, baskets = [], {}
    for kota in DESTINATIONS:
        r, n_b = _rules_for(m[m.Destination == kota], 0.02, 3, 5)
        baskets[kota] = n_b
        if r is not None:
            r.insert(0, "Destination", kota)
            all_rules.append(r)
    all_rules = (pd.concat(all_rules, ignore_index=True)
                 .sort_values(["Destination", "lift"], ascending=[True, False]))
    top_region = all_rules[all_rules.lift > 1].groupby("Destination", as_index=False).head(5)

    users = chi_square_tests()["users"][["UserId", "VisitMode_Dominan"]]
    seg = m.merge(users, on="UserId", how="left")
    seg_rules = []
    for kota in DESTINATIONS:
        for md in MODES:
            part = seg[(seg.Destination == kota) & (seg.VisitMode_Dominan == md)]
            r, _ = _rules_for(part, 0.03, 2, 10)
            if r is not None:
                r.insert(0, "Segmen", md)
                r.insert(0, "Destination", kota)
                seg_rules.append(r)
    seg_rules = (pd.concat(seg_rules, ignore_index=True)
                 .sort_values(["Destination", "Segmen", "lift"], ascending=[True, True, False]))
    top_seg = seg_rules[seg_rules.lift > 1].groupby(["Destination", "Segmen"], as_index=False).head(3)
    return {"all": all_rules, "top_region": top_region, "seg_all": seg_rules,
            "top_seg": top_seg, "baskets": baskets}


# ---------------------------------------------------------------------------
# 7. Predictive modeling: Regresi Logistik vs KNN
# ---------------------------------------------------------------------------
FEATURES = ["Destination", "VisitMode", "Origin", "AttractionType", "VisitQuarter"]


@st.cache_resource(show_spinner="Melatih Regresi Logistik dan KNN (sekali saja)…")
def model_results() -> dict:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    m = build_master()["master"]
    X, y, groups = m[FEATURES], m["HighRating"], m["UserId"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(sgkf.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    baseline = [X_tr[c].mode()[0] for c in FEATURES]
    prep = ColumnTransformer([("cat", OneHotEncoder(drop=baseline, handle_unknown="ignore"), FEATURES)])
    models = {
        "Regresi Logistik Biner": Pipeline([("prep", prep), ("clf", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42))]),
        "KNN (k=15)": Pipeline([("prep", prep), ("clf", KNeighborsClassifier(n_neighbors=15))]),
    }
    evals, curves, cms = [], {}, {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        evals.append({"Model": name, "Accuracy": accuracy_score(y_te, pred),
                      "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
                      "F1-Score": f1_score(y_te, pred), "ROC-AUC": roc_auc_score(y_te, prob)})
        fpr, tpr, _ = roc_curve(y_te, prob)
        curves[name] = (fpr, tpr)
        cms[name] = confusion_matrix(y_te, pred)
    lr = models["Regresi Logistik Biner"]
    names = [f.replace("cat__", "") for f in lr.named_steps["prep"].get_feature_names_out()]
    coefs = lr.named_steps["clf"].coef_[0]
    odds = pd.DataFrame({"Fitur": names, "Koefisien_Logit": coefs, "Odds_Ratio": np.exp(coefs)})
    odds["Variabel"] = odds.Fitur.str.split("_", n=1).str[0]
    odds["Kategori"] = odds.Fitur.str.split("_", n=1).str[1]
    odds = odds.sort_values("Odds_Ratio", ascending=False).reset_index(drop=True)
    return {"eval": pd.DataFrame(evals), "odds": odds, "curves": curves, "cms": cms,
            "baseline": dict(zip(FEATURES, baseline)), "n_train": len(tr), "n_test": len(te),
            "pos_train": y_tr.mean(), "pos_test": y_te.mean(),
            "intercept": float(lr.named_steps["clf"].intercept_[0])}


# ---------------------------------------------------------------------------
# 8. Prioritas aksi (sel 110-112 notebook)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def action_lists() -> dict:
    m = build_master()["master"]
    a = (m.groupby(["Destination", "Attraction", "AttractionType"])
         .agg(Jumlah_Ulasan=("Rating", "count"), Mean_Rating=("Rating", "mean"),
              Proporsi_HighRating=("HighRating", lambda x: round(x.mean() * 100, 1)))
         .reset_index())
    fix = (a[(a.Jumlah_Ulasan >= 20) & (a.Mean_Rating < 3.95)]
           .sort_values(["Destination", "Mean_Rating"]))
    gems = (a[a.Jumlah_Ulasan.between(10, 150) & (a.Mean_Rating >= 4.5)]
            .sort_values(["Destination", "Mean_Rating"], ascending=[True, False]))
    return {"all": a, "fix": fix, "gems": gems}


STRATEGY = {
    "Bali": {
        "temuan": "Volume tertinggi; kuat pada wisata pura pesisir & rekreasi keluarga; wisatawan internasional cenderung lebih kritis.",
        "rekomendasi": "Terapkan tiket terusan (bundling) Uluwatu–Tanah Lot (lintas segmen) & Kuta Beach–Waterbom Bali (Family), disertai peningkatan standar layanan bagi turis internasional.",
    },
    "Malang": {
        "temuan": "Kepuasan tertinggi (didominasi domestik & wisata alam); jalur pantai selatan memiliki asosiasi kunjungan kuat.",
        "rekomendasi": "Promosikan paket wisata jalur pantai selatan (Balekambang–Goa Cina) untuk segmen Couples & paket alam–relaksasi untuk Family guna menarik pasar luar daerah.",
    },
    "Yogyakarta": {
        "temuan": "Rata-rata rating terendah & proporsi keluhan tertinggi; pola ulasan terkonsentrasi pada ikon tunggal.",
        "rekomendasi": "Prioritaskan audit fasilitas & manajemen keramaian pada atraksi bervolume tinggi ber-rating rendah, serta susun paket kurasi ikon budaya + Hidden Gem (Gua/Museum Sejarah).",
    },
}


# ---------------------------------------------------------------------------
# 9. Hasil pemodelan RESMI dari output notebook (sel 103 & 105)
#    Ditampilkan apa adanya karena split StratifiedGroupKFold bisa sedikit
#    berbeda antar versi scikit-learn.
# ---------------------------------------------------------------------------
NOTEBOOK_EVAL = pd.DataFrame([
    {"Model": "Regresi Logistik Biner", "Accuracy": 0.6216, "Precision": 0.8568,
     "Recall": 0.6255, "F1-Score": 0.7231, "ROC-AUC": 0.6643},
    {"Model": "KNN (k=15)", "Accuracy": 0.7827, "Precision": 0.7970,
     "Recall": 0.9727, "F1-Score": 0.8761, "ROC-AUC": 0.5993},
])
NOTEBOOK_SPLIT = {"n_train": 39300, "n_test": 9908, "pos_train": 0.7916, "pos_test": 0.7900}
_odds = [
    ("AttractionType_Caverns & Caves", 1.541, 4.671), ("AttractionType_Water Parks", 1.264, 3.540),
    ("AttractionType_History Museums", 0.775, 2.170), ("AttractionType_Ballets", 0.639, 1.894),
    ("AttractionType_Ancient Ruins", 0.582, 1.789), ("VisitMode_Business", 0.551, 1.735),
    ("AttractionType_National Parks", 0.536, 1.708), ("AttractionType_Volcanos", 0.411, 1.508),
    ("Origin_Domestik", 0.374, 1.454), ("AttractionType_Spas", 0.350, 1.419),
    ("VisitMode_Friends", 0.054, 1.056), ("VisitMode_Family", 0.009, 1.009),
    ("VisitQuarter_Q4", 0.001, 1.001), ("VisitQuarter_Q2", -0.010, 0.990),
    ("VisitMode_Solo", -0.031, 0.969), ("AttractionType_Flea & Street Markets", -0.041, 0.960),
    ("VisitQuarter_Q1", -0.078, 0.925), ("Destination_Malang", -0.085, 0.919),
    ("AttractionType_Religious Sites", -0.164, 0.848), ("AttractionType_Speciality Museums", -0.264, 0.768),
    ("AttractionType_Neighborhoods", -0.336, 0.715), ("AttractionType_Points of Interest & Landmarks", -0.358, 0.699),
    ("AttractionType_Historic Sites", -0.556, 0.573), ("AttractionType_Waterfalls", -0.907, 0.404),
    ("Origin_Tidak Diketahui", -0.932, 0.394), ("AttractionType_Beaches", -0.956, 0.385),
    ("Destination_Yogyakarta", -1.070, 0.343),
]
NOTEBOOK_ODDS = pd.DataFrame(_odds, columns=["Fitur", "Koefisien_Logit", "Odds_Ratio"])
NOTEBOOK_ODDS["Variabel"] = NOTEBOOK_ODDS.Fitur.str.split("_", n=1).str[0]
NOTEBOOK_ODDS["Kategori"] = NOTEBOOK_ODDS.Fitur.str.split("_", n=1).str[1]
