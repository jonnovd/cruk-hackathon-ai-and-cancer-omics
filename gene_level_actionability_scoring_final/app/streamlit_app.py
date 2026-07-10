"""Gene-Level Druggability & Drug-Intelligence Dashboard.

Paste a gene list → the app scores each gene's druggability/actionability with the
trained enriched model, ranks them, and for each highly-druggable gene shows the
transparent evidence breakdown plus the real drug-development intelligence: which
drugs have been developed, by whom, their mechanism, market size, competition and
patents.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DRUG_FEATURE_PROFILE", "enriched")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.explain import _shap_on_inputs, _family_matrix

st.set_page_config(page_title="Gene Druggability & Drug Intelligence",
                   page_icon="💊", layout="wide")

DRUGS_JSON = ROOT / "data" / "drug_intelligence" / "drugs_by_gene.json"
WEB_JSON = ROOT / "data" / "drug_intelligence" / "web_intel.json"
MODEL_FILE = config.run_dirs(12)["model_file"]

TIER_NAMES = config.TIER_NAMES
TIER_COLORS = {0: "#56B4E9", 1: "#009E73", 2: "#E69F00", 3: "#D55E00"}


# --------------------------------------------------------------------------- #
# Cached loaders                                                               #
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_features():
    df = pd.read_csv(config.ENRICHED_FILE, dtype=str, keep_default_na=False)
    df["_gene_up"] = df[config.ID_COLUMN].str.upper()
    return df


@st.cache_data
def load_drugs():
    return json.loads(DRUGS_JSON.read_text()) if DRUGS_JSON.exists() else {}


@st.cache_data
def load_web():
    return json.loads(WEB_JSON.read_text()).get("genes", {}) if WEB_JSON.exists() else {}


def _coerce(df):
    out = df.copy()
    for c in config.FEATURES:
        out[c] = pd.to_numeric(out[c].replace("N/A", np.nan), errors="coerce")
    return out


@st.cache_data
def score_genes(genes_up: tuple):
    """Predict druggability for the requested genes (those present in the table)."""
    feat = load_features()
    model = load_model()
    sub = feat[feat["_gene_up"].isin(genes_up)].drop_duplicates("_gene_up")
    if sub.empty:
        return pd.DataFrame(), sub
    X = _coerce(sub)[config.FEATURES]
    pred = model.predict(X)
    score = np.clip(pred, 0, 3) / 3 * 100
    tier = np.clip(np.rint(pred), 0, 3).astype(int)
    res = pd.DataFrame({
        "gene": sub[config.ID_COLUMN].values,
        "druggability_score": np.round(score, 1),
        "predicted_pred": np.round(pred, 3),
        "predicted_tier": [TIER_NAMES[t] for t in tier],
        "known_TDL": [TIER_NAMES[int(t)] if t not in ("", "N/A") else "unlabelled"
                      for t in sub[config.TARGET].values],
    }).sort_values("druggability_score", ascending=False).reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))
    return res, sub.set_index("_gene_up")


@st.cache_data
def gene_evidence(gene_up: str):
    """Per-evidence-family SHAP contribution for one gene."""
    feat = load_features()
    model = load_model()
    row = feat[feat["_gene_up"] == gene_up].drop_duplicates("_gene_up")
    if row.empty:
        return None
    X = _coerce(row)[config.FEATURES].reset_index(drop=True)
    shap_df, base = _shap_on_inputs(model, X)
    fam = _family_matrix(shap_df).iloc[0]
    return fam.sort_values(), base, float(model.predict(X)[0])


EXAMPLES = "EGFR, KRAS, ERBB2, BRAF, ALK, BTK, PARP1, BCL2, CDK6, TP53, MYC, OR2T1, GABRA1, PTGS2"


# --------------------------------------------------------------------------- #
# UI                                                                           #
# --------------------------------------------------------------------------- #
st.title("💊 Gene Druggability & Drug-Intelligence Dashboard")
st.caption("Rank candidate genes by actionability, then drill into the real "
           "drug-development landscape for each — powered by a cross-validated "
           "R²≈0.91 / macro-F1≈0.90 model on 81 real features.")

with st.sidebar:
    st.header("Input genes")
    txt = st.text_area("Gene symbols (comma / newline separated)", EXAMPLES, height=160)
    if st.button("Use example oncology targets"):
        txt = EXAMPLES
    genes = [g.strip().upper() for g in txt.replace("\n", ",").split(",") if g.strip()]
    st.write(f"**{len(genes)}** genes entered")
    st.divider()
    st.markdown("**Tiers**  \n🔴 Tclin (approved drug) · 🟠 Tchem (potent compound)  \n"
                "🟢 Tbio (biology known) · 🔵 Tdark (understudied)")

if not genes:
    st.info("Enter a gene list in the sidebar to begin.")
    st.stop()

res, sub = score_genes(tuple(sorted(set(genes))))
missing = sorted(set(genes) - set(res["gene"].str.upper()) if not res.empty else genes)

if res.empty:
    st.warning("None of the entered genes are in the feature table.")
    st.stop()

drugs, web = load_drugs(), load_web()

left, right = st.columns([1.1, 1])
with left:
    st.subheader(f"Ranked by druggability ({len(res)} scored)")
    show = res[["rank", "gene", "druggability_score", "predicted_tier", "known_TDL"]]
    st.dataframe(show, hide_index=True, use_container_width=True,
                 column_config={"druggability_score": st.column_config.ProgressColumn(
                     "Druggability (0-100)", min_value=0, max_value=100, format="%.1f")})
    if missing:
        st.caption(f"Not in feature table (not scored): {', '.join(missing)}")
with right:
    st.subheader("Score distribution")
    st.bar_chart(res.set_index("gene")["druggability_score"], height=340)

st.divider()

# ---- per-gene drill-down ----
st.subheader("🔬 Gene drill-down")
pick = st.selectbox("Select a gene", res["gene"].tolist())
pick_up = pick.upper()
row = res[res["gene"].str.upper() == pick_up].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Druggability score", f"{row['druggability_score']:.1f}/100")
c2.metric("Predicted tier", row["predicted_tier"])
c3.metric("Known TDL", row["known_TDL"])
dr = drugs.get(pick_up, {})
c4.metric("Approved drugs", dr.get("n_approved_drugs", 0))

tab_ev, tab_drugs, tab_market = st.tabs(
    ["🧬 Evidence breakdown", "💊 Drugs developed", "📈 Market & competition"])

with tab_ev:
    st.markdown("**Why this score?** SHAP contribution of each evidence family "
                "to the predicted tier (positive = pushes toward more actionable).")
    ev = gene_evidence(pick_up)
    if ev is None:
        st.info("No feature data for this gene.")
    else:
        fam, base, pred = ev
        fam = fam[fam.abs() > 1e-4]
        ev_df = pd.DataFrame({"evidence_family": fam.index, "contribution": fam.values})
        st.bar_chart(ev_df.set_index("evidence_family")["contribution"], height=360,
                     horizontal=True)
        st.caption(f"baseline {base:.2f} + evidence contributions = predicted {pred:.2f}")

with tab_drugs:
    if dr.get("n_approved_drugs", 0) > 0:
        st.markdown(f"**{dr['n_approved_drugs']} approved drug(s)** developed against "
                    f"**{pick}** (DrugCentral / ChEMBL via TCRD):")
        dd = pd.DataFrame(dr["approved_drugs"])
        st.dataframe(dd, hide_index=True, use_container_width=True)
    else:
        st.info(f"No approved drugs recorded for {pick} in TCRD.")
    if dr.get("n_bioactive_compounds", 0) > 0:
        st.caption(f"🧪 {dr['n_bioactive_compounds']:,} bioactive compounds recorded"
                   + (f" · max pChEMBL activity {dr['max_pchembl_activity']}"
                      if dr.get("max_pchembl_activity") else ""))

with tab_market:
    w = web.get(pick_up)
    if not w:
        st.info(f"No curated market/competition/patent intelligence for {pick} yet. "
                "The showcase set includes: " + ", ".join(sorted(web)))
    else:
        fd = w.get("flagship_drug", {})
        m1, m2 = st.columns(2)
        m1.metric("Market size", w.get("market_size_usd", "n/a"))
        m2.metric("Flagship drug", fd.get("name", "n/a"),
                  help=fd.get("note", ""))
        st.markdown(f"**Flagship developer:** {fd.get('developer','n/a')}  ·  "
                    f"**Annual sales:** {fd.get('annual_sales_usd','n/a')}")
        st.markdown("**Lead developers:** " + ", ".join(w.get("lead_developers", [])))
        if w.get("emerging_players"):
            st.markdown("**Emerging players / biotech pipeline:** "
                        + ", ".join(w["emerging_players"]))
        st.markdown(f"**Competition:** {w.get('competition','')}")
        st.markdown(f"**Clinical notes:** {w.get('clinical_notes','')}")
        st.markdown(f"**Patents:** {w.get('patent_note','')}")
        with st.expander("Sources"):
            for s in w.get("sources", []):
                st.markdown(f"- {s}")

st.divider()
st.caption("Druggability model: enriched 81-feature GPU XGBoost (run v12). Drug "
           "catalogue: TCRD (DrugCentral/ChEMBL). Market/patent intel: curated web "
           "sources (July 2026). Evidence families: config.FEATURE_FAMILIES.")
