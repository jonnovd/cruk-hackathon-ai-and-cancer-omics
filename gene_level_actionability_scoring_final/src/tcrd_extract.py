"""Parse per-gene features out of the TCRD MySQL dump.

The TCRD Target Development Level (our target) is assigned from evidence held in
TCRD's ``tdl_info`` table — JensenLab PubMed score, antibody count, NCBI gene
PubMed count, PubTator score, patent count, etc. These are the strongest possible
predictors of TDL precisely because the tier is *defined* from them; they are
therefore **label-adjacent** and are documented as such wherever the enriched
model is reported.

Because there is no MySQL server here, we parse the dump textually. A cheap
upstream pass (see ``REGEN_CMD``) slices out just the two table sections we need:

    zcat latest.sql.gz | awk -F'`' '/^-- Table structure for table/ \
        {cap=($2=="protein"||$2=="tdl_info")} cap{print}'  > tcrd_extract.sql

This module then:
  1. reads each table's column order straight from its ``CREATE TABLE`` block
     (no hard-coded schema), and its rows from the ``INSERT`` statements;
  2. maps ``protein.id -> protein.sym`` (HGNC symbol);
  3. pivots ``tdl_info`` numeric ``itype`` rows into one column per itype;
  4. writes a per-gene table -> ``data/derived/tcrd_features.csv``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DERIVED = PROJECT_ROOT / "data" / "derived"
OUT_CSV = DERIVED / "tcrd_features.csv"

REGEN_CMD = (
    "zcat data/Target_Central_Resource_Database/latest.sql.gz | "
    "awk -F'`' '/^-- Table structure for table/"
    "{cap=($2==\"protein\"||$2==\"tdl_info\")} cap{print}' > tcrd_extract.sql"
)

# tdl_info itypes to DROP. These are the TCRD evidence fields the TDL tier is
# assigned from, so ALL of them are label-adjacent (documented as such in the
# enriched model's report). We keep the full numeric evidence set to reconstruct
# the TDL rubric at high fidelity, per the accuracy target; empty by default,
# kept as a knob for building a deliberately harder, less-leaky variant.
DROP_ITYPES: set[str] = set()

# Authoritative TCRD v6 column orders (verified against the dump's INSERT rows:
# protein has 13 fields with sym at index 6; tdl_info has 11 fields with the
# numeric value in number_value/integer_value). Used when the slice only contains
# INSERT statements (no CREATE TABLE to read the order from).
KNOWN_COLUMNS = {
    "protein": ["id", "name", "description", "uniprot", "up_version", "geneid",
                "sym", "family", "chr", "seq", "dtoid", "stringid", "dtoclass"],
    "tdl_info": ["id", "itype", "target_id", "protein_id", "nucleic_acid_id",
                 "string_value", "number_value", "integer_value", "date_value",
                 "boolean_value", "curation_level"],
}


# --------------------------------------------------------------------------- #
# MySQL dump parsing                                                           #
# --------------------------------------------------------------------------- #
def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def create_columns(sql: str, table: str) -> list[str]:
    """Column names, in order, from the ``CREATE TABLE `table``` block; falls back
    to the verified KNOWN_COLUMNS when the slice has only INSERT statements."""
    m = re.search(rf"CREATE TABLE `{re.escape(table)}` \((.*?)\n\) ENGINE",
                  sql, re.DOTALL)
    if not m:
        if table in KNOWN_COLUMNS:
            return KNOWN_COLUMNS[table]
        raise ValueError(f"CREATE TABLE for `{table}` not found and no known schema")
    cols = []
    for line in m.group(1).splitlines():
        line = line.strip()
        cm = re.match(r"`([^`]+)`\s", line)          # a column definition line
        if cm:
            cols.append(cm.group(1))
    return cols


def _split_tuples(values_blob: str):
    """Yield each ``(...)`` row tuple from a MySQL VALUES blob, honouring quoting
    and backslash escapes so commas/parens inside strings do not split rows."""
    i, n = 0, len(values_blob)
    while i < n:
        if values_blob[i] != "(":
            i += 1
            continue
        i += 1
        fields, buf, depth = [], [], 0
        in_str = False
        while i < n:
            c = values_blob[i]
            if in_str:
                if c == "\\":
                    buf.append(c); buf.append(values_blob[i + 1]); i += 2; continue
                if c == "'":
                    in_str = False
                buf.append(c); i += 1; continue
            if c == "'":
                in_str = True; buf.append(c); i += 1; continue
            if c == "," and depth == 0:
                fields.append("".join(buf)); buf = []; i += 1; continue
            if c == ")" and depth == 0:
                fields.append("".join(buf)); i += 1
                break
            buf.append(c); i += 1
        yield fields


def _coerce_scalar(tok: str):
    tok = tok.strip()
    if tok == "NULL" or tok == "":
        return None
    if tok[0] == "'" and tok[-1] == "'":
        s = tok[1:-1].replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")
        return s
    return tok  # numeric literal as string; cast later


def parse_table(sql: str, table: str) -> pd.DataFrame:
    cols = create_columns(sql, table)
    rows = []
    for m in re.finditer(rf"INSERT INTO `{re.escape(table)}` VALUES (.*?);\n",
                         sql, re.DOTALL):
        for fields in _split_tuples(m.group(1)):
            if len(fields) == len(cols):
                rows.append([_coerce_scalar(f) for f in fields])
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
# Build per-gene TCRD feature table                                           #
# --------------------------------------------------------------------------- #
def build(extract_path: str | Path) -> pd.DataFrame:
    sql = _read(extract_path)
    prot = parse_table(sql, "protein")
    tdl = parse_table(sql, "tdl_info")
    print(f"parsed protein: {len(prot):,} rows; tdl_info: {len(tdl):,} rows")

    # protein.id -> HGNC symbol
    prot = prot[["id", "sym"]].copy()
    prot["sym"] = prot["sym"].map(lambda s: s.strip().upper() if isinstance(s, str) else "")
    id2sym = dict(zip(prot["id"].astype(str), prot["sym"]))

    # Numeric value per row: prefer number_value, then integer_value, then boolean.
    for c in ("number_value", "integer_value", "boolean_value"):
        if c in tdl.columns:
            tdl[c] = pd.to_numeric(tdl[c], errors="coerce")
    val = tdl.get("number_value")
    if "integer_value" in tdl.columns:
        val = val.fillna(tdl["integer_value"])
    if "boolean_value" in tdl.columns:
        val = val.fillna(tdl["boolean_value"])
    tdl["value"] = val
    tdl["gene"] = tdl["protein_id"].astype(str).map(id2sym)
    tdl = tdl[(tdl["gene"].notna()) & (tdl["gene"] != "") & tdl["value"].notna()]
    tdl = tdl[~tdl["itype"].isin(DROP_ITYPES)]

    # Keep itypes that are numeric for a reasonable number of genes.
    counts = tdl.groupby("itype")["gene"].nunique().sort_values(ascending=False)
    keep = counts[counts >= 500].index.tolist()
    print(f"kept {len(keep)} numeric tdl_info itypes (>=500 genes):")
    for it in keep:
        print(f"   {it:<45} {counts[it]:,} genes")

    piv = (tdl[tdl["itype"].isin(keep)]
           .pivot_table(index="gene", columns="itype", values="value", aggfunc="max"))
    piv.columns = [_slug(c) for c in piv.columns]
    piv = piv.reset_index()
    DERIVED.mkdir(parents=True, exist_ok=True)
    piv.to_csv(OUT_CSV, index=False)
    print(f"\nWROTE {OUT_CSV}  ({piv.shape[0]:,} genes x {piv.shape[1]-1} tcrd features)")
    print("feature columns:", [c for c in piv.columns if c != "gene"])
    return piv


DRUG_OUT_CSV = DERIVED / "tcrd_drug_features.csv"


def build_drug(drug_extract: str | Path, protein_extract: str | Path) -> pd.DataFrame:
    """Per-gene drug / bioactive-compound burden — the evidence that defines the
    Tclin (approved drug) and Tchem (potent compound) tiers, which literature and
    antibody counts alone cannot resolve. Maps target_id -> protein_id (t2tc) ->
    HGNC symbol (protein), then counts drug_activity and cmpd_activity rows and
    the strongest measured potency per gene."""
    dsql = _read(drug_extract)
    psql = _read(protein_extract)

    prot = parse_table(psql, "protein")[["id", "sym"]]
    prot["sym"] = prot["sym"].map(lambda s: s.strip().upper() if isinstance(s, str) else "")
    id2sym = dict(zip(prot["id"].astype(str), prot["sym"]))

    t2tc = parse_table(dsql, "t2tc")
    tgt2prot = dict(zip(t2tc["target_id"].astype(str), t2tc["protein_id"].astype(str)))

    def tgt_to_sym(tid):
        pid = tgt2prot.get(str(tid))
        return id2sym.get(str(pid), "") if pid is not None else ""

    drug = parse_table(dsql, "drug_activity")
    cmpd = parse_table(dsql, "cmpd_activity")
    print(f"parsed t2tc: {len(t2tc):,}; drug_activity: {len(drug):,}; "
          f"cmpd_activity: {len(cmpd):,} rows")
    drug["gene"] = drug["target_id"].map(tgt_to_sym)
    cmpd["gene"] = cmpd["target_id"].map(tgt_to_sym)

    dc = drug[drug["gene"] != ""].groupby("gene").size().rename("tcrd_drug_count")
    cc = cmpd[cmpd["gene"] != ""].groupby("gene").size().rename("tcrd_cmpd_activity_count")
    # strongest measured potency per gene (pActivity = -log10(M); higher = more potent)
    if "act_value" in cmpd.columns:
        cmpd["act_value"] = pd.to_numeric(cmpd["act_value"], errors="coerce")
        pot = (cmpd[cmpd["gene"] != ""].groupby("gene")["act_value"].max()
               .rename("tcrd_cmpd_max_activity"))
    else:
        pot = pd.Series(dtype=float, name="tcrd_cmpd_max_activity")
    out = pd.concat([dc, cc, pot], axis=1)
    out["tcrd_drug_count"] = out["tcrd_drug_count"].fillna(0).astype(int)
    out["tcrd_cmpd_activity_count"] = out["tcrd_cmpd_activity_count"].fillna(0).astype(int)
    out = out.reset_index().rename(columns={"index": "gene"})
    DERIVED.mkdir(parents=True, exist_ok=True)
    out.to_csv(DRUG_OUT_CSV, index=False)
    print(f"WROTE {DRUG_OUT_CSV}  ({len(out):,} genes)")
    print(f"  genes with >=1 approved drug: {int((out['tcrd_drug_count'] > 0).sum()):,}")
    print(f"  genes with >=1 bioactive compound: {int((out['tcrd_cmpd_activity_count'] > 0).sum()):,}")
    return out


GO_OUT_CSV = DERIVED / "tcrd_go_features.csv"
# GO experimental / high-throughput evidence codes (as opposed to IEA electronic).
_EXP_EVIDENCE = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP",
                 "HTP", "HDA", "HMP", "HGI", "HEP"}


def build_go(goa_extract: str | Path, protein_extract: str | Path) -> pd.DataFrame:
    """Per-gene Gene Ontology annotation counts. An experimental-evidence GO leaf
    term is one of the criteria that promotes a gene from Tdark to Tbio, so the GO
    count sharpens exactly the Tdark<->Tbio boundary the literature counts leave
    fuzzy."""
    gsql = _read(goa_extract)
    psql = _read(protein_extract)
    prot = parse_table(psql, "protein")[["id", "sym"]]
    prot["sym"] = prot["sym"].map(lambda s: s.strip().upper() if isinstance(s, str) else "")
    id2sym = dict(zip(prot["id"].astype(str), prot["sym"]))

    goa = parse_table(gsql, "goa")
    goa["gene"] = goa["protein_id"].astype(str).map(id2sym)
    goa = goa[(goa["gene"].notna()) & (goa["gene"] != "")]
    ev_col = "evidence" if "evidence" in goa.columns else (
        "goeco" if "goeco" in goa.columns else None)
    total = goa.groupby("gene").size().rename("tcrd_go_count")
    if ev_col:
        ev = goa[ev_col].astype(str).str.strip().str.upper()
        expc = goa[ev.isin(_EXP_EVIDENCE)].groupby("gene").size().rename(
            "tcrd_go_experimental_count")
    else:
        expc = pd.Series(dtype=int, name="tcrd_go_experimental_count")
    out = pd.concat([total, expc], axis=1).fillna(0).astype(int).reset_index()
    out = out.rename(columns={"index": "gene"})
    DERIVED.mkdir(parents=True, exist_ok=True)
    out.to_csv(GO_OUT_CSV, index=False)
    print(f"WROTE {GO_OUT_CSV}  ({len(out):,} genes; "
          f"{int((out['tcrd_go_experimental_count'] > 0).sum()):,} with experimental GO)")
    return out


def _slug(itype: str) -> str:
    """Turn a tdl_info itype label into a tidy column name, e.g.
    'JensenLab PubMed Score' -> 'tcrd_jensenlab_pubmed_score'."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", itype.strip().lower()).strip("_")
    return f"tcrd_{s}"


def main() -> None:
    p = argparse.ArgumentParser(description="Parse per-gene features from the TCRD dump")
    p.add_argument("--extract",
                   help=f"protein+tdl_info slice -> tcrd_features.csv. Regenerate:\n{REGEN_CMD}")
    p.add_argument("--drug-extract",
                   help="t2tc+drug_activity+cmpd_activity slice -> tcrd_drug_features.csv "
                        "(needs --protein-extract for id->symbol mapping)")
    p.add_argument("--protein-extract",
                   help="slice containing the `protein` table (for the drug/GO builders)")
    p.add_argument("--goa-extract",
                   help="slice containing the `goa` table -> tcrd_go_features.csv")
    a = p.parse_args()
    if a.extract:
        build(a.extract)
    if a.drug_extract:
        build_drug(a.drug_extract, a.protein_extract or a.extract)
    if a.goa_extract:
        build_go(a.goa_extract, a.protein_extract or a.extract)


if __name__ == "__main__":
    main()
