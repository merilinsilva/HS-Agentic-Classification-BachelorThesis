"""
This script merges material data from multiple Excel and optional csv files, without changing its row count nor order.
Additionally, it populates attributes and status fields, cleans up BOM columns and write combined_data.xlsx

Sources:
-   tarif_codes_materials.xlsx: key is Material ID and it's the base file
-   Material_Config.xlsx, BOM_Chains.xlsx, Material_Status.xlsx are all look-up files
-   Material_Weights.csv, Material_UoM.csv and ZZVC_E1_FORMAT.csv are optional but were used to resolve physical attributes etc.

Output: combined_data.py

"""

#######IMPORTS
import os
import re
import sys
from pathlib import Path
import pandas as pd
##############

########PATHS
ROOT = Path(__file__).resolve().parents[2]  # repository root, derived from this file's location
FILE_TARIF = str(ROOT / "data/raw_data/tarif_codes_materials.xlsx")
FILE_CONFIGS = str(ROOT / "data/raw_data/Material_Configs.xlsx")
FILE_CHAINS = str(ROOT / "data/raw_data/BOM_Chains.xlsx")
FILE_STATUS = str(ROOT / "data/raw_data/Material_Status.xlsx")
FILE_WEIGHTS = str(ROOT / "data/raw_data/Material_Weights.csv")   # MARA, optional
FILE_UOM = str(ROOT / "data/raw_data/Material_UoM.csv")           # MARM, optional
FILE_FORMATS = str(ROOT / "data/raw_data/ZZVC_E1_FORMAT.csv")     # board formats, optional
FILE_OUT = str(ROOT / "data/processed_data/combined_data.xlsx")
#############
####### Look up key variations
KEY_TARIF = "Material ID"
KEY_LOOKUP = "%Material_ID"     # Material_Configs, BOM_Chains
KEY_STATUS = "Material ID"      # Material_Status
#######

##### regarded physical characteristics
COLUMNS_CONFIGS = [
    "Cfg Class", "Cfg Grade",
    "Cfg TH (mm)", "Cfg TH (in)",
    "Cfg L (mm)", "Cfg W (mm)", "Cfg L (in)", "Cfg W (in)",
    "Cfg SL (in)", "Cfg SW (in)",
    "Cfg Grammage (g/m2)", "Cfg Core",
    "Cfg DI (mm)", "Cfg DI (in)", "Cfg DO (mm)", "Cfg DO (in)",
    "Cfg L (m)", "Cfg L (ft)",
    "Cfg Radial build (mm)", "Cfg Radial build (in)",
    "Cfg Roll volume conv factor",
    "Cfg Weight (kg)", "Cfg Weight (lb)",
    "Cfg Weight Net (kg)", "Cfg Weight Net (lb)",
    "Cfg Unit weight net (kg)", "Cfg Unit weight net (lb)",
    "Cfg Quantity (pc)", "Cfg Off-cut factor (%)",
    "Cfg Multilayer (Y/N)", "Cfg Glued (Y/N)",
]
#####

###### BOM and further info
COLUMNS_CHAINS = [
    "Chain_Plant", "Chain_Path",
    "Level 1 Name", "Level 2 Name", "Level 3 Name",
    "Level 4 Name", "Level 5 Name", "Level 6 Name",
    "Brand Name", "Paper colour",
    "Nitrogen", "Texture", "Air Permeability",
    "MATERIAL_D", "MATERIAL_E", "MATERIAL_F", "MATERIAL_UKR",
    "Material Type",
]
#######

# BOM_Chains names these root attributes with a "Root" prefix; they are
# renamed on load so COLUMNS_CHAINS and the output use the short names
RENAME_CHAINS = {
    "Root Brand Name": "Brand Name",
    "Root Paper colour": "Paper colour",
    "Root Nitrogen": "Nitrogen",
    "Root Texture": "Texture",
    "Root Air Permeability": "Air Permeability",
    "Root Material D": "MATERIAL_D",
    "Root Material E": "MATERIAL_E",
    "Root Material F": "MATERIAL_F",
    "Root Material UKR": "MATERIAL_UKR",
    "Root Material Type": "Material Type",
}

# Status info comes from Material_Status.xlsx, not from BOM_Chains
COLUMNS_STATUS = ["Status info"]

# Suffixes used only when a selected column name already exists in the base
SUFFIX_CONFIGS = "_CFG"
SUFFIX_CHAINS = "_CHAIN"
SUFFIX_STATUS = "_STATUS"

# Separator when one material has several differing values in a lookup
MULTI_VALUE_SEP = " | "

EXCEL_CELL_LIMIT = 32_767

# BOM output: only the level columns are kept; these are dropped after the
# attribute step (which reads Chain_Path)
BOM_LEVEL_COLS = [f"Level {i} Name" for i in range(1, 7)]
BOM_DROP_COLS = ["Chain_Plant", "Chain_Path"]

# Material Status column (copy of Status info, placed next to the ID)
NEW_STATUS_COL = "Material Status"
STATUS_SEP = " ; "

# Material number patterns and weight units for later extracting physical characteristics from the material nums
BOARD_NO = re.compile(r"^E1(\w{4})\.(\d{5})\.(\w{3})$")   # E14006.00670.051
PAPER_NO = re.compile(r"^E3(\w{5})\.(\d{4})[RS]")          # E3EK525.0075R2449
TO_KG = {"KG": 1.0, "G": 0.001, "LB": 0.45359237, "TO": 1000.0}


def normalise_id(value) -> str:
    """
    This function normalizes the Material ID by stripping whitespace, dropping trailing zeros etc.
    It is only used for comparisons and the original ID is not changed.
    """
    # empty values
    if value is None:
        return ""
    # remove trailing white spaces
    text = str(value).strip()
    # empty values
    if text.lower() in ("nan", "none", ""):
        return ""
    # remove trailing decimal zero
    text = re.sub(r"\.0$", "", text)
    if text.isdigit():
        text = text.lstrip("0") or "0"
    # always upper case
    return text.upper()


def load_table(path: str, key_column: str) -> pd.DataFrame:
    """
    This function reads the excel as text and adds _join_key
    """
    file = Path(path)
    if not file.exists():
        sys.exit(f"ERROR: {path} not found in {Path.cwd()}")

    df = pd.read_excel(file, dtype=str)
    # removes stray whitespaces or a byte order markers in header cells
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    # if there is not material key, i raise an error
    if key_column not in df.columns:
        raise KeyError(
            f"ERROR: column '{key_column}' not found in {path}.\n"
            f"       Columns present: {list(df.columns)}"
        )

    df["_join_key"] = df[key_column].map(normalise_id)
    print(f"  {path}: {len(df):,} rows, {len(df.columns) - 1} columns")
    return df


def select_columns(df: pd.DataFrame, wanted: list, label: str) -> pd.DataFrame:
    """
    This function filters for only the columns I wish to keep. Missing ones are reported, not fatal.
    """
    present = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        print(f"WARNING {label}: columns not found, skipped: {missing}")
        print(f"available: {[c for c in df.columns if c != '_join_key']}")
    return df[["_join_key"] + present]


def _collapse_series(values: pd.Series) -> str:
    """
    This function collapses multiple lookup rows for a single material into one value per column.
    If all non-empty values match, one is kept. Otherwise, they are joined in row order.
    """
    # list of values
    vals = values.fillna("").astype(str).tolist()
    non_empty = {v for v in vals if v != ""}
    # take one value (generator for efficiency)
    if len(non_empty) <= 1:
        return next(iter(non_empty), "")
    # join values
    return MULTI_VALUE_SEP.join(vals)


def collapse_duplicates(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    This function drops empty IDs and reduces the data to one row per material - deduplication
    """
    before = len(df)
    # remove empty ids
    df = df[df["_join_key"] != ""]
    blank = before - len(df)
    if blank:
        print(f"{label}: {blank:,} rows dropped (blank ID)")

    dup_ids = df["_join_key"].duplicated(keep=False)
    n_materials = df.loc[dup_ids, "_join_key"].nunique()
    if not n_materials:
        return df

    print(f"{label}: {n_materials:,} materials with multiple rows, "
          f"collapsed (differing values joined with '{MULTI_VALUE_SEP.strip()}')")
    # non-duplicate entries
    unique_part = df[~dup_ids]
    dup_part = (
        df[dup_ids]
        .groupby("_join_key", sort=False)
        .agg(_collapse_series)
        .reset_index()
    )
    # merge
    return pd.concat([unique_part, dup_part], ignore_index=True)


def add_suffix_on_collision(df: pd.DataFrame, taken: set, suffix: str) -> pd.DataFrame:
    """
    This function renames any col in df that is already taken (not _join_key) by apending suffic to 
    its name.
    """
    return df.rename(columns={
        c: f"{c}{suffix}" for c in df.columns
        if c != "_join_key" and c in taken
    })


def match_rate(combined: pd.DataFrame, columns: list, label: str) -> None:
    """
    this function computes how many rows have at least one non-missing value across the columns.
    """
    total = len(combined)
    if not columns or not total:
        return
    # Before fillna, unmatched rows are NaN in every lookup column
    matched = combined[columns].notna().any(axis=1).sum()
    print(f"matched in {label:<8}: {matched:,} ({matched / total:.1%})")
    if matched / total < 0.5:
        print(f"WARNING: fewer than half matched {label} - check ID formats")


def join_distinct(values: pd.Series) -> str:
    """
    This function collects unique, non-empty string values in order and joins them into one string
    """
    vals = []
    for v in values:
        v = str(v).strip()
        if v and v.lower() != "nan" and v not in vals:
            vals.append(v)
    return STATUS_SEP.join(vals)


def weight_key(value) -> str:
    """
    This function get the ID form for the MARA / MARM weight lookups. Unlike normalise_id it keeps
    a trailing ".0", because e.g. E.3A24721 and E.3A24721.0 are different
    materials in Material_Weights.csv.
    """
    text = str(value).strip()
    return text.lstrip("0") if text.isdigit() else text


def clean_bom_cell(value) -> str:
    """
    This function cleans the BOM cells, by deduplicating them and joining the parts with 
    pipes. It keeps the first-seen order.
    """
    if not isinstance(value, str):
        return value
    parts = []
    # separate at pipe symbol
    for part in value.split(MULTI_VALUE_SEP):
        part = part.strip()
        if part and part.lower() != "nan" and part not in parts:
            parts.append(part)
    # after deduplication, joins parts again
    return MULTI_VALUE_SEP.join(parts)


def num(v):
    """
    This function standarized floats
    """
    try:
        f = float(str(v).replace("’", "").replace("'", ""))
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def from_number(mat):
    """
    For entries without Grade, thicknes and board format, this function tries to get
    the values from the material number.
    """
    # Get board material ids
    m = BOARD_NO.match(mat)
    if m:
        # grade, thickness in mm, board format
        return m.group(1), int(m.group(2)) / 100, m.group(3)
    # same for paper
    m = PAPER_NO.match(mat)
    if m:
        return m.group(1), int(m.group(2)) / 1000, None
    return None, None, None


def chain_material(path):
    """
    This function gets the first board ord paper material below the root of the bom chain
    """
    for part in str(path).strip("|").split("|")[1:]:
        if BOARD_NO.match(part) or PAPER_NO.match(part):
            return part
    return None


def load_optional_csv(path: str):
    """
    This function checks if one of the optional csv files exist, logs and returns None if missing.
    If it exists, the columns are read, headers are cleaned, row count is printed and df is returned.
    """
    p = Path(path)
    if not p.exists():
        print(f"NOTE: {path} not found, skipped")
        return None
    df = pd.read_csv(p, dtype=str)
    # I converted csv to excel or displayed them with excel and that causes sometimes byte order marks to appear, so these are removed
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    print(f"  {path}: {len(df):,} rows")
    return df


def fill_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thus function fills thickness, length, width, grade and weight per material.
    Order per attribute:
      Thickness / Grade : configuration -> material number -> board/paper in the BOM chain
      Length / Width    : configuration -> board format code (ZZVC_E1_FORMAT)
      Weight (net, kg)  : configuration -> MARA net weight -> MARM (kg per piece)
    """
    # MARA net / gross weight in kg
    w = load_optional_csv(FILE_WEIGHTS)
    mara_net, mara_gross = {}, {}
    # I skip processing if the optional weights csv was not found
    if w is not None:
        for _, r in w.iterrows():
            # I skip rows whose weight unit is not in the conversion table
            f = TO_KG.get(str(r.get("MARA Weight unit")).strip().upper())
            if f is None:
                continue
            mat = weight_key(r["MATNR"])
            # i parse numeric net and gross weights for the current row
            n, g = num(r.get("MARA Net weight")), num(r.get("MARA Gross weight"))
            if n and n > 0:
                mara_net[mat] = n * f
            # i store positive gross weights converted to kilograms
            if g and g > 0:
                mara_gross[mat] = g * f

    # MARM: alternative unit KG for materials counted in pieces -> kg per base unit
    u = load_optional_csv(FILE_UOM)
    marm_kg = {}
    # i skip processing if optional UoM csv isnt available
    if u is not None:
        for _, r in u[u["MARM Alt unit"].str.strip().str.upper() == "KG"].iterrows():
            # I parse numerator and denominator for the KG conversion ratio
            z, n = num(r["MARM Numerator"]), num(r["MARM Denominator"])
            if z and n:
                # i save the kg per base unit using the reciprocal of z/n
                marm_kg[weight_key(r["MATNR"])] = n / z   # 1 KG = z/n base units

    # Board format code -> length / width in mm
    f = load_optional_csv(FILE_FORMATS)
    fmt = {}
    if f is not None:
        for _, r in f.iterrows():
            # i parse length and width dimensions in mm
            L, W = num(r.get("LENGTH_MM")), num(r.get("WIDTH_MM"))
            if L and W:
                # i zero pad format codes to 3 digits and map to (length, width)
                fmt[str(r["FCODE"]).zfill(3)] = (L, W)
    # physical attr
    out = {k: [] for k in [
        "Attr Grade", "Attr Grade_Source", "Attr TH (mm)", "Attr TH_Source",
        "Attr L (mm)", "Attr W (mm)", "Attr LW_Source",
        "Attr Weight net (kg)", "Attr Weight_Source", "Attr Weight gross (kg)"]}

    for _, r in df.iterrows():
        mat = str(r[KEY_TARIF]).strip()
        # i normalize material ids for the weight lookup tables
        key = weight_key(r[KEY_TARIF])
        g_no, th_no, fcode = from_number(mat)
        # i extract bom chain material if a chain path is available
        ch = chain_material(r.get("Chain_Path"))
        g_ch, th_ch, _ = from_number(ch) if ch else (None, None, None)

        # Grade
        g = r.get("Cfg Grade")
        # i prefer explicit configuration grade when present and not '-'
        if isinstance(g, str) and g.strip() and g != "-":
            out["Attr Grade"].append(g); out["Attr Grade_Source"].append("configuration")
        elif g_no:
            # i fall back to grade parsed from the material id if not available in general
            out["Attr Grade"].append(g_no); out["Attr Grade_Source"].append("material number")
        elif g_ch:
            out["Attr Grade"].append(g_ch); out["Attr Grade_Source"].append(f"board/paper in BOM ({ch})")
        else:
            # i record missing grae and source when non of the rules resolve it
            out["Attr Grade"].append(None); out["Attr Grade_Source"].append(None)

        # Thickness
        th = num(r.get("Cfg TH (mm)"))
        # actual thickness data preferred
        if th:
            out["Attr TH (mm)"].append(th); out["Attr TH_Source"].append("configuration")
        elif th_no:
            # parsed from material id if not available
            out["Attr TH (mm)"].append(th_no); out["Attr TH_Source"].append("material number")
        elif th_ch:
            out["Attr TH (mm)"].append(th_ch); out["Attr TH_Source"].append(f"board/paper in BOM ({ch})")
        else:
            out["Attr TH (mm)"].append(None); out["Attr TH_Source"].append(None)

        # Length / width
        L, W = num(r.get("Cfg L (mm)")), num(r.get("Cfg W (mm)"))
        if L and W:
            src = "configuration"
        elif fcode and fcode in fmt:
            (L, W), src = fmt[fcode], f"board format code {fcode}"
        else:
            L = W = src = None
        # i append resolved length, width, and source for this row
        out["Attr L (mm)"].append(L); out["Attr W (mm)"].append(W); out["Attr LW_Source"].append(src)

        # Weight
        wn = num(r.get("Cfg Unit weight net (kg)")) or num(r.get("Cfg Weight Net (kg)")) or num(r.get("Cfg Weight (kg)"))
        if wn:
            src = "configuration"
        elif key in mara_net:
            # fallback to MARA net weight in kg
            wn, src = mara_net[key], "MARA net weight"
        elif key in marm_kg:
            wn, src = marm_kg[key], "MARM unit conversion"
        else:
            # i clear net weight and source when no source has a value
            wn = src = None
        out["Attr Weight net (kg)"].append(wn); out["Attr Weight_Source"].append(src)
        out["Attr Weight gross (kg)"].append(mara_gross.get(key))

    for k, v in out.items():
        # I assign each collected attribute list as a column on df
        df[k] = v

    for c in ["Attr Grade", "Attr TH (mm)", "Attr L (mm)", "Attr Weight net (kg)"]:
        share = df[c].notna().mean()
        # I print the coverage percentage for each key attribute column
        print(f"{c:<22}: {share:.1%} of rows have a value")
    return df


###### Here I load the tables
print("Reading input files ...")
tarif = load_table(FILE_TARIF, KEY_TARIF)
configs = load_table(FILE_CONFIGS, KEY_LOOKUP)
chains = load_table(FILE_CHAINS, KEY_LOOKUP).rename(columns=RENAME_CHAINS)
status = load_table(FILE_STATUS, KEY_STATUS)
status_lookup = (status[status["_join_key"] != ""]
                 .groupby("_join_key")[COLUMNS_STATUS[0]].agg(join_distinct))

##### I select the columns i want and merge
print("\nPreparing lookup tables ...")
configs = collapse_duplicates(select_columns(configs, COLUMNS_CONFIGS, "Configs"), "Configs")
chains = collapse_duplicates(select_columns(chains, COLUMNS_CHAINS, "Chains"), "Chains")
status = collapse_duplicates(select_columns(status, COLUMNS_STATUS, "Status"), "Status")

####### deduplication etc
taken = set(tarif.columns)
configs = add_suffix_on_collision(configs, taken, SUFFIX_CONFIGS)
taken |= set(configs.columns)
chains = add_suffix_on_collision(chains, taken, SUFFIX_CHAINS)
taken |= set(chains.columns)
status = add_suffix_on_collision(status, taken, SUFFIX_STATUS)

####### left join
print("\nMerging ...")
rows_before = len(tarif)
combined = tarif.merge(configs, on="_join_key", how="left")
combined = combined.merge(chains, on="_join_key", how="left")
combined = combined.merge(status, on="_join_key", how="left")

if len(combined) != rows_before:
    sys.exit(f"ERROR: row count changed ({rows_before:,} -> {len(combined):,}); "
             "duplicate keys survived in a lookup table")

cfg_cols = [c for c in configs.columns if c != "_join_key"]
chain_cols = [c for c in chains.columns if c != "_join_key"]
print(f"  base rows          : {rows_before:,}")
match_rate(combined, cfg_cols, "Configs")
match_rate(combined, chain_cols, "Chains")
match_rate(combined, [c for c in status.columns if c != "_join_key"], "Status")

####### I get material attributes and the material status
print("\nFilling material attributes ...")
combined = fill_attributes(combined)

statuses = combined["_join_key"].map(status_lookup).fillna("")
combined.insert(combined.columns.get_loc(KEY_TARIF) + 1, NEW_STATUS_COL, statuses)
print(f"  {NEW_STATUS_COL:<22}: {statuses.ne('').mean():.1%} of rows have a value")

print("\nCleaning BOM levels ...")
present_cols = [c for c in BOM_LEVEL_COLS if c in combined.columns]
for col in present_cols:
    combined[col] = combined[col].map(clean_bom_cell)
combined = combined.drop(columns=[c for c in BOM_DROP_COLS if c in combined.columns])
print(f"  kept {present_cols}, dropped {BOM_DROP_COLS}")

####### I clean the data
combined = combined.drop(columns=["_join_key"]).fillna("")

truncated = 0
for column in combined.columns:
    too_long = combined[column].astype(str).str.len() > EXCEL_CELL_LIMIT
    if too_long.any():
        truncated += int(too_long.sum())
        combined.loc[too_long, column] = (
            combined.loc[too_long, column].astype(str).str[:EXCEL_CELL_LIMIT - 3] + "..."
        )
if truncated:
    print(f"  NOTE: {truncated:,} cell(s) truncated at {EXCEL_CELL_LIMIT:,} characters")

####### Finally, I create the combined_data.xlsx

out = sys.argv[1] if len(sys.argv) > 1 else FILE_OUT
print(f"\nWriting {out} ...")
# Write to a temp file first, so a failed write (e.g. iCloud timeout)
# never leaves a half-written file in place of the old one.
Path(out).parent.mkdir(parents=True, exist_ok=True)
tmp = out + ".tmp.xlsx"
combined.to_excel(tmp, index=False, engine="openpyxl")
os.replace(tmp, out)
print(f"  {len(combined):,} rows x {len(combined.columns)} columns")
print("\nDone.")