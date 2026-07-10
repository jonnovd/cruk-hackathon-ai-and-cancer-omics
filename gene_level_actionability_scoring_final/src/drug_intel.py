"""Per-gene drug-intelligence catalogue from the TCRD dump (real data).

Turns the TCRD `drug_activity` (DrugCentral approved drugs) and `cmpd_activity`
(ChEMBL / Guide-to-Pharmacology bioactive compounds) tables into a per-gene
catalogue of *which drugs / compounds have been developed against each gene* —
the base layer the Streamlit dashboard shows for every highly-druggable gene.
Web-sourced intelligence (clinical-trial stage, developer firms, financing,
patents, competition) is merged on top separately (see data/drug_intelligence/).

    python -m src.drug_intel --drug-extract <tcrd_drugs.sql> --protein-extract <tcrd_extract.sql>

Output: data/drug_intelligence/drugs_by_gene.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .tcrd_extract import parse_table, _read


def _s(v) -> str:
    """Safe string: '' for NULL/NaN/non-str."""
    return v.strip() if isinstance(v, str) else ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "drug_intelligence"
OUT_JSON = OUT_DIR / "drugs_by_gene.json"


def build_catalog(drug_extract: str | Path, protein_extract: str | Path) -> dict:
    dsql, psql = _read(drug_extract), _read(protein_extract)
    prot = parse_table(psql, "protein")[["id", "sym"]]
    prot["sym"] = prot["sym"].map(lambda s: s.strip().upper() if isinstance(s, str) else "")
    id2sym = dict(zip(prot["id"].astype(str), prot["sym"]))
    t2tc = parse_table(dsql, "t2tc")
    tgt2sym = {str(t): id2sym.get(str(p), "")
               for t, p in zip(t2tc["target_id"], t2tc["protein_id"])}

    drug = parse_table(dsql, "drug_activity")
    drug["gene"] = drug["target_id"].astype(str).map(tgt2sym)
    drug = drug[(drug["gene"].notna()) & (drug["gene"] != "")]

    cmpd = parse_table(dsql, "cmpd_activity")
    cmpd["gene"] = cmpd["target_id"].astype(str).map(tgt2sym)
    cmpd = cmpd[(cmpd["gene"].notna()) & (cmpd["gene"] != "")]
    if "act_value" in cmpd.columns:
        cmpd["act_value"] = pd.to_numeric(cmpd["act_value"], errors="coerce")

    catalog: dict[str, dict] = {}
    for gene, g in drug.groupby("gene"):
        drugs = []
        seen = set()
        for _, r in g.iterrows():
            name = _s(r.get("drug"))
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            drugs.append({
                "drug": name,
                "mechanism": _s(r.get("action_type")) or None,
                "description": _s(r.get("nlm_drug_info")) or None,
                "chembl_id": _s(r.get("cmpd_chemblid")) or None,
                "source": _s(r.get("source")) or None,
            })
        catalog[gene] = {
            "approved_drugs": sorted(drugs, key=lambda d: d["drug"].lower()),
            "n_approved_drugs": len(drugs),
        }

    # bioactive-compound summary (Tchem evidence)
    for gene, g in cmpd.groupby("gene"):
        entry = catalog.setdefault(gene, {"approved_drugs": [], "n_approved_drugs": 0})
        entry["n_bioactive_compounds"] = int(len(g))
        if "act_value" in g.columns and g["act_value"].notna().any():
            entry["max_pchembl_activity"] = round(float(g["act_value"].max()), 2)
        chembls = [c for c in g.get("cmpd_chemblid", pd.Series(dtype=str)).dropna().unique()][:25]
        if chembls:
            entry["example_compound_chembl_ids"] = list(chembls)
    for entry in catalog.values():
        entry.setdefault("n_bioactive_compounds", 0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(catalog, indent=2))
    n_drug = sum(1 for v in catalog.values() if v["n_approved_drugs"] > 0)
    print(f"WROTE {OUT_JSON}  ({len(catalog):,} genes; {n_drug:,} with approved drugs)")
    # a few examples
    top = sorted(catalog.items(), key=lambda kv: -kv[1]["n_approved_drugs"])[:8]
    for g, v in top:
        names = ", ".join(d["drug"] for d in v["approved_drugs"][:6])
        print(f"   {g:<10} {v['n_approved_drugs']:3d} drugs  e.g. {names}")
    return catalog


def main() -> None:
    p = argparse.ArgumentParser(description="Build per-gene drug catalogue from TCRD")
    p.add_argument("--drug-extract", required=True)
    p.add_argument("--protein-extract", required=True)
    a = p.parse_args()
    build_catalog(a.drug_extract, a.protein_extract)


if __name__ == "__main__":
    main()
