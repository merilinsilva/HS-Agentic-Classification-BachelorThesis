"""
This script reports, per product family, how many root materials have their BOM chains traced down to pulp. A chain reached pulp if its path contains
pulp mixture (E1_H/E3_H), a raw pulp (E1_R/E3_R) or raw pulp num.
It is open if it ends on an unresolved class item, empty classed don't count. Each root material then lands in one of four groups:
-   fully traced: reaches pulp, nothing open
-   partly traced: pulp reached, some chains open
-   no pulp but still open -> bad
-   no pulp and nothing open -> chains ending with materials with no BOM (e.g. purchased parts)
"""
##### IMPORTS
import sys
from pathlib import Path
import pandas as pd
#####

### global vars
ROOT = Path(__file__).resolve().parents[2]  # repository root, derived from this file's location
DEFAULT = ROOT / "data/raw_data/BOM_Chains.xlsx"

PULP = r"\|E[13]_H\.|\|E[13]_R\.|\|400\d{4}\|"
FAMILIES = [("E1", "E1 board"), ("E3", "E3 paper"), ("E2", "E2 components"),
            ("E.", "E. drawing-based parts")]
COLS = ["%Material_ID", "Chain_Path", "Chain_Leaf_ID", "Chain_Leaf_Source"]
###

def load(path: Path) -> pd.DataFrame:
    """
    This function loads the bom chains (csv and excel)
    """
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=COLS)
    else:
        df = pd.read_excel(path, dtype=str, usecols=COLS).fillna("")
    return df


def family(mat: str) -> str:
    """
    this function checks what material groups the parts stem from
    """
    for prefix, name in FAMILIES:
        if mat.startswith(prefix):
            return name
    return "Other"


def main():
    # here i get the path given or use the default
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    df = load(path)

    # I count the ones reaching pulp and ones open/unresolved
    df["pulp"] = df["Chain_Path"].str.contains(PULP, regex=True)
    df["open"] = (df["Chain_Leaf_Source"].str.contains("unresolved", case=False)
                  & (df["Chain_Leaf_ID"] != "[E0WA_KG]"))
    # Here the groups are computed
    roots = df.groupby("%Material_ID").agg(pulp=("pulp", "any"), open=("open", "any"))
    roots["family"] = roots.index.map(family)
    roots["state"] = "No pulp, nothing open"
    roots.loc[roots.pulp & ~roots.open, "state"] = "Fully traced to pulp"
    roots.loc[roots.pulp & roots.open, "state"] = "Partly traced"
    roots.loc[~roots.pulp & roots.open, "state"] = "No pulp, still open"

    # i count root materials per family and state, in the fixed families order, so families without any roots still appear as rows of zeros
    order = [name for _, name in FAMILIES]
    t = pd.crosstab(roots.family, roots.state).reindex(order).fillna(0).astype(int)
    # i add any state col that never occurred, so the table always has four
    for c in ["Fully traced to pulp", "Partly traced", "No pulp, still open", "No pulp, nothing open"]:
        if c not in t:
            t[c] = 0
    t.insert(0, "Root materials", t.sum(axis=1))
    # i format the counts as strings with separators for display and show the fully traced share as a percentage of that family's roots
    out = pd.DataFrame({
        "Product family": t.index,
        "Root materials": t["Root materials"].map("{:,}".format),
        "Fully traced to pulp": [f"{f:,} ({f / n:.0%})" for f, n in zip(t["Fully traced to pulp"], t["Root materials"])],
        "Partly traced": t["Partly traced"].map("{:,}".format),
        "No pulp, still open": t["No pulp, still open"].map("{:,}".format),
        "No pulp, nothing open": t["No pulp, nothing open"].map("{:,}".format),
    })
    # i print a header with the overall nums across all families first, then the per-family table
    total = len(roots)
    full = (roots.state == "Fully traced to pulp").sum()
    print(f"File: {path}")
    print(f"Chains: {len(df):,}   Root materials (all families): {total:,}   "
          f"Fully traced: {full:,} ({full / total:.0%})\n")
    print(out.to_string(index=False))

    out_path = ROOT / "data/statistics/BOM_coverage_stats.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWritten: {out_path}")


if __name__ == "__main__":
    main()