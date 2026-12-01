"""
This script loads the datasets from SAP (silver dev and test set and gold set), into clean tables and is harness code that runs before the LLM.
The agent never reads the files itself.
It keeps all columns, which the LLM will see per condition and these conditions are decided in serialize.py.

Here, codes are normalized to Hs-6, labels are derived and internal IDs are removed from the BOM texts, and invalid codes are flagged

"""

#######IMPORTS
import re
from pathlib import Path
import pandas as pd
#############

# Here I define all relevant paths for the datasets and the nomenclature to check for code validity
base_path = Path(__file__).resolve().parents[1]  # repository root, derived from this file's location
sap_dir = base_path / "data/weidmann_SAP_final_data"
nomenclature_path = base_path / "data/nomenclature_2022/hs_nomenclature_2022.xlsx"

# Next, I define the different sap data splits
sap_files = {
    "dev": sap_dir / "dev/sap_silver_dev.xlsx",
    "test": sap_dir / "test/sap_silver_test.xlsx",
    "gold": sap_dir / "gold_set.xlsx"
}

# I define the column names of the plant code entries
plant_codes = ["HTS_5610", "HTS_5810", "HTS_5210", "HTS_5510", "HTS_5D10", "HTS_5G10"]

# And the BOM Columns
bom_cols = [f"Level {i} Name" for i in range(1, 7)]

# And the physical attributes
physical_cols = ["TH (mm)", "L (mm)", "W (mm)", "Weight net (kg)", "Weight gross (kg)", "Grammage (g/m2)", "L (m)", "DI (mm)", "DO (mm)"]

# And the gold set columns (renamed)
gold_cols = {
    "Top 1": "gold_top1",
    "Top 2": "gold_top2",
    "Top 3": "gold_top3",
    "GIR and Chapter or Heading Notes": "gold_gri_notes",
    "Justification": "gold_justification"
}

# I define the regex that should find any material ids in the BOMs
re_id = re.compile(r"\s-\s[\w.\-]+")  # " - E2I60.5172F", " - E2I60-F-201770"

def hs6(code:str|int|float) -> str:
    """
    This function standardizes codes to hs6 and odd numbers need a missing leading 0.
    """
    # Here None is returned, is the code is empty
    if pd.isna(code) or str(code).strip() == "":
        return None
    # Removes dots etc
    digit = re.sub(r"\D", "", str(code))
    # Handle odd codes
    if len(digit) % 2 == 1:
        digit = "0" + digit

    return digit[:6] if len(digit) >= 6 else None

def anonymize_bom(bom_text:str) -> str:
    """
    This function removes material IDs from the BOM texts and cleans pipe separators
    """
    # Empty bom level entries (2-6)
    if pd.isna(bom_text) or str(bom_text).strip() == "":
        return ""
    text = re_id.sub("", str(bom_text))
    # remove stars
    text = re.sub(r"\s*\*\s*", " ", text)
    # remove extra pipes or leading pipes
    return re.sub(r"\s*\|\s*", " | ", text).strip(" |")

def clean_description(text, material_id):
    """
    This function removes the material's own ID (e.g. ' - E3EKLD0.0500R1608') and any other
    attached ID from a description, so no internal identifier reaches the LLM.
    """
    if pd.isna(text) or str(text).strip() == "":
        return ""
    s = str(text)
    if pd.notna(material_id):
        s = s.replace(str(material_id), "")      # the material's own ID, wherever it appears
    s = re_id.sub("", s)                          # any other " - ID" pattern
    return re.sub(r"\s+", " ", s).strip(" -")     # tidy spaces and a leftover " -"

def clean_physical_attributes(value: str | int) -> str:
    """
    This function turns float artifacts into rounded versions, non-numbers remain
    """
    if pd.isna(value) or str(value).strip() == "":
        return ""
    try:
        return f"{float(value):g}"
    # non-number
    except ValueError:
        return str(value).strip()

def load_hs6() -> set:
    """
    This function loads the valid HS 2022 subheadings from the nomenclature.
    """
    hs6_code = pd.read_excel(nomenclature_path, "HS6", dtype=str)
    return set(hs6_code["HS6"].map(hs6).dropna())

def load_set(split_set: str, valid_hs6: set | None = None) -> pd.DataFrame:
    """
    This function loads one of the datasets into a clean table with all columns plus:
    - hs6_<plant> : the plant's code as HS-6, None if empty
    - valid_<plant>: boolean, whether the hs-6 exists in HS '22
    - n_plants: plants with code
    - agreement: share of plants that agree with the most common code
    - label: code that evaluation compares against (silver = Most Common Code, gold: Top-1 code)
    - label_top3: the expert's top 3 codes, only for gold set for top-3 accuracy
    """
    if valid_hs6 is None:
        valid_hs6 = load_hs6()

    # I set dtype as string to keep numbers as strings
    df = pd.read_excel(sap_files[split_set], dtype=str)
    df["split"] = split_set

    # Here, I clean the texts and numbers
    for col in bom_cols:
        if col in df:
            df[col] = df[col].map(anonymize_bom)
    for col in physical_cols:
        if col in df:
            df[col] = df[col].map(clean_physical_attributes)
    for c in ["Material", "MATERIAL_D", "MATERIAL_F", "MATERIAL_UKR"]:
        if c in df:
            df[c] = [clean_description(t, mid) for t, mid in zip(df[c], df["Material ID"])]

    # Now I get the plant codes as hs6 and check for validity
    for col in plant_codes:
        df[f"hs6_{col}"] = df[col].map(hs6)
        df[f"valid_{col}"] = df[f"hs6_{col}"].map(lambda h: h in valid_hs6 if pd.notna(h) else None)

    # Here I define new cols
    hs6_cols = [f"hs6_{col}" for col in plant_codes]
    df["most_common_hs6"] = df["Most Common Code"].map(hs6)
    df["n_plants"] = df[hs6_cols].notna().sum(axis=1)
    df["agreement"] = df[hs6_cols].eq(df["most_common_hs6"], axis=0).sum(axis=1) / df["n_plants"]

    # Next I get the labels
    if split_set == "gold":
        df = df.rename(columns=gold_cols)
        for col in ["gold_top1", "gold_top2", "gold_top3"]:
            df[col] = df[col].map(hs6)
        df["label"] = df["gold_top1"]
        df["label_top3"] = df[["gold_top1", "gold_top2", "gold_top3"]].apply(lambda r: [h for h in r if pd.notna(h)], axis=1)
        # I check the codes for validity
        bad = df[~df["label"].isin(valid_hs6)]
        if len(bad):
            print(f"WARNING gold: {len(bad)} expert codes not in HS '22", bad[["Material ID", "gold_top1"]].to_dict("records"))

    else:
        df["label"] = df["most_common_hs6"]
        df["label_top3"] = df["label"].map(lambda h: [h] if pd.notna(h) else [])

    # Rows without a label are reported
    missing = df["label"].isna().sum()
    if missing:
        print(f"{split_set}: {missing} rows without label dropped")
        df = df[df["label"].notna()]

    return df.reset_index(drop=True)

def dedupe_materials(df: pd.DataFrame, name: str = "") -> pd.DataFrame:
    """
    This function keeps one row per Material ID. The silver files contain exact duplicate rows
    (test: 6382 rows, 5432 materials; dev: 250 rows, 241 materials; every column identical), which would count
    a material twice in the evaluation and give it a double vote in the kNN reference.
    The first occurrence is kept, so the order of the rows does not change.
    """
    out = df.drop_duplicates("Material ID", keep="first").reset_index(drop=True)
    if len(out) < len(df):
        print(f"{name}: {len(df) - len(out)} duplicate material rows dropped ({len(out)} materials left)")
    return out

def subsample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """
    This function draws a reproducible sample of about n materials, stratified by HS4 of the label,
    so that the code distribution of the split is kept. Every HS4 keeps at least one material.
    Used for the silver test set, since running all of its rows is too costly and the file is sorted by Material ID,
    so the first n rows (--n) would only cover a few material families.
    The sample is drawn first and deduplicated afterwards, so that the sample stays the same as in the runs
    that were made before deduplication (504 rows -> the same 499 materials).
    """
    if n >= len(df):
        return dedupe_materials(df, "sample")
    frac = n / len(df)
    hs4 = df["label"].str[:4]
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby(hs4)]
    # shuffle so materials of one HS4 are not processed in a block
    sample = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return dedupe_materials(sample, "sample")

def load_all() -> dict[str, pd.DataFrame]:
    """
    This function loads every split and checks for overlaps between them to avoid leaks.
    """
    valid_hs6 = load_hs6()
    splits = {s: load_set(s, valid_hs6) for s in sap_files}

    ids = {s: set(df["Material ID"]) for s, df in splits.items()}
    for a, b in [("dev", "test"), ("dev", "gold"), ("test", "gold")]:
        overlap = ids[a] & ids[b]
        if overlap:
            print(f"WARNING: {len(overlap)} materials in both {a} and {b}: {sorted(overlap)[:5]} ...")

    return splits

def report(splits: dict[str, pd.DataFrame]):
    """
    This function prints the data findings, size plant agreement, and invalid codes per plant
    This is more for personal diagnostics and for later analysis
    """
    for s, df in splits.items():
        print(f"\n {s}: {len(df)} materials")
        print(f"Full plant agreement: {(df['agreement'] == 1).mean():.1%}")
        for col in plant_codes:
            value = df[f"valid_{col}"].dropna()
            if len(value):
                print(f" {col}: {len(col)} codes, {(~value.astype(bool)).sum()} not in HS '22 ({(~value.astype(bool)).mean():.1%})")

# Here I print the report
if __name__ == "__main__":
    splits = load_all()
    report(splits)
    gold = splits["gold"]
    print(gold[["Material ID", "Material", "label", "label_top3", "most_common_hs6", "agreement"]].head())


