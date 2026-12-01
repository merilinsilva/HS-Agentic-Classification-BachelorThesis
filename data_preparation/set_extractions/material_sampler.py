"""
This script selects a max diverse sample of k materials for the gold set that is reviewed by HS-experts. 
It works in the following stages;
1. colapse input into one row per material
2. build schema-resilient weighted feature matrix
3. pick materials via stratified seeding (one per HS4, rarest first)
4. greedy k-center sampling
5. export the ordered sample with a summary and coverage sheets

Unless --overwrite is passed, input column layout is perserved, keys are frozen and existing files are protected
"""
###### IMPORTS
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.spatial.distance import pdist
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
######

# Paths and global vars
ROOT = Path(__file__).resolve().parents[2]  # repository root, derived from this file's location
SRC = ROOT / Path("data/filtered_data/combined_data_hs_codes_with_attributes.xlsx")
K = 300
OUT = ROOT / Path(f"data/filtered_data/hs_review_sample_{K}_active_test.xlsx")
SEED = 42

# Separator used by combine_data.py when one material had several differing
# values in a logoodup (e.g. several BOM chains).
MULTI_SEP = " | "

# How much each feature block counts towards "different". Tune these.
WEIGHTS = {
    "hs": 3.0,
    "name": 2.5,
    "hier": 2.0,
    "cfg": 1.5,
    "chain": 1.5,
    "num": 1.0,
    "flags": 1.0,
}

# relevant columns
HTS_COLS = ["HTS_5610", "HTS_5810", "HTS_5210", "HTS_5510", "HTS_5D10", "HTS_5G10"]

HIER_COLS = ["Material Group", "PH1 Text", "PH2 Text", "PH3 Text", "PH4 Text",
             "PH5 Text", "Material State"]
CHAIN_CAT_COLS = ["Level 1 Name", "Level 2 Name", "Level 3 Name",
                  "Brand Name", "Paper colour", "Texture"]
LEVEL_COLS = [f"Level {i} Name" for i in range(1, 7)]

# Names as written by data_filtering.ipynb (no "Cfg " / "Attr " prefix,
# metric units only). Grade, thickness, L/W and weight are the combined
# configuration / derived attributes from combine_data.py.
CFG_CAT_COLS = ["Class", "Grade", "Core"]
CFG_NUM_COLS = [
    "TH (mm)", "Grammage (g/m2)", "L (mm)", "W (mm)",
    "DI (mm)", "DO (mm)", "L (m)", "Radial build (mm)",
    "Weight net (kg)", "Off-cut factor (%)",
]



# Separator when one material has several rows with differing values
REVIEW_SEP = " ; "
EXCEL_MAX = 32000
# Header row and the columns up to and including this one stay visible
# (Material ID, Material, status, group and product hierarchy PH1-PH4)
FREEZE_THROUGH = "PH4 Text"
MAX_COL_WIDTH = 50

# Columns stored as numbers (codes such as HTS stay text)
NUMERIC_COLS = set(CFG_NUM_COLS) | {"Weight gross (kg)", "Roll volume conv factor"}


#### helper functions

def present(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """
    This function filters for relevant columns
    """
    return [c for c in cols if c in df.columns]


def report_missing(df: pd.DataFrame, cols: list[str], label: str) -> None:
    """
    This function returns the desired columns that arent found in the given data
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [{label}] not in input, skipped: {missing}")


def first_value(s: pd.Series) -> pd.Series:
    """
    This function gives the first BOM value
    """
    return s.astype(str).str.split(MULTI_SEP, n=1, regex=False).str[0].str.strip()


def to_number(s: pd.Series) -> pd.Series:
    """
    This function parses the first value of a cell and transforms it as a number, handling periodt and comma
    separation
    """
    # remove non digits and characters that aren't dots, commas or minus signs
    t = first_value(s).str.replace(r"[^\d,.\-]", "", regex=True)
    # extract entries with commas and periodts
    both = t.str.contains(",", regex=False) & t.str.contains(".", regex=False)
    # i remove periods on flagged entries so they arent teated as decimal points
    t = t.mask(both, t.str.replace(".", "", regex=False))
    # remaining commas are standardized to periods
    t = t.str.replace(",", ".", regex=False)
    # str to numbers, unparseable values are turned into NaN values
    return pd.to_numeric(t, errors="coerce")


def digits(s: pd.Series) -> pd.Series:
    """
    This function cleans codes so only digits remain
    """
    return s.astype(str).str.replace(r"\D", "", regex=True)


def empty(v) -> bool:
    """
    This function checks if a passed argument is empty
    """
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() in ("", "-", "nan", "NaN")


def join_distinct(s: pd.Series):
    """
    This function collects unique, non-empty values from a Series for a single material.
    It joins distinct entries with REVIEW_SEP and falls back to '-' if it is empty and returns None.
    It also truncates strings that exceed EXCEL_MAX
    """
    # a collection for unique, trimmed non-emoty values in found order
    vals = []
    # i iterate through the series
    for v in s:
        # keep non empty unseen values
        if not empty(v) and str(v).strip() not in vals:
            vals.append(str(v).strip())
    # when no non-empty values where collected
    if not vals:
        has_dash = any(str(v).strip() == "-" for v in s)
        # '-' if placeolder exists else None
        return "-" if has_dash else None
    # join collected unique values
    out = REVIEW_SEP.join(vals)
    # truncate
    return out if len(out) <= EXCEL_MAX else out[:EXCEL_MAX] + " ... (cut)"


def is_numeric_col(name: str) -> bool:
    """
    This function checks if the column is a numeric one
    """
    return name in NUMERIC_COLS


def cell_number(v):
    """
    This function transforms a text cell as int/float if it is a plain number, otherwise it remains unchanged.
    """
    if isinstance(v, str):
        # \u2019 is ' (curly apostrophe)
        t = v.strip().replace("\u2019", "").replace("'", "")
        try:
            f = float(t)
        except ValueError:
            return v
        return int(f) if f.is_integer() and "." not in t else f
    return v

### I load and collapse the entries to one row per material

def load_materials(src: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    This function gets the materials from the companed data, cleans the column headers,
    collapes multi-row classification characteristics such as ATNAM into per-material summary columns.
    It also logs row-to-material reduction counts and returns both the deduplicated material table and the raw table.
    """
    raw = pd.read_excel(src, dtype=str).fillna("")
    # I strip Byte Order Marks characters and surrounding whitespace from the column names
    raw.columns = [str(c).replace("\uFEFF", "").strip() for c in raw.columns]
    n_rows = len(raw)
    # i define optional sap classification columns that may appear in older exports
    class_cols = ["ATNAM", "ATWRT", "num(ATFLV)", "ATINN", "WERKS"]
    if "ATNAM" in raw.columns:
        agg = {
            "n_class_rows": ("ATNAM", lambda s: int((s != "").sum())),
            # I count distinct non-empty characteristic names per material
            "n_class_chars": ("ATNAM", lambda s: s[s != ""].nunique()),
            "class_chars": ("ATNAM", lambda s: "|".join(sorted(set(s[s != ""])))),
        }
        if "ATWRT" in raw.columns:
            # here, i join sorted unique non-empty characteristic values with "|"
            agg["class_values"] = ("ATWRT", lambda s: "|".join(sorted(set(s[s != ""]))))
        if "WERKS" in raw.columns:
            agg["n_class_plants"] = ("WERKS", lambda s: s[s != ""].nunique())
        #i aggregate classification fields per material id into one row each
        cls = raw.groupby("Material ID").agg(**agg).reset_index()
        mat = raw.drop_duplicates("Material ID").drop(columns=present(raw, class_cols))
        # here i attach the aggregated classification summary columns to the deduplicated materials
        mat = mat.merge(cls, on="Material ID", how="left")
    else:
        mat = raw.drop_duplicates("Material ID").copy()

    for c in ["n_class_rows", "n_class_chars"]:
        # here i transform the coerce count columns to numeric values and fill missing values with 0
        mat[c] = pd.to_numeric(mat[c], errors="coerce").fillna(0) if c in mat.columns else 0.0

    print(f"loaded {src}: {n_rows:,} rows -> {len(mat):,} materials")
    # I reset the index on the deduplicated material table and return both DataFrames
    return mat.reset_index(drop=True), raw


### Now I do some feature engineering


def add_features(m: pd.DataFrame) -> pd.DataFrame:
    """
    This function adds some features that are helpful for sampling etc.
    """
    print("\ncolumn availability:")

    # Name: "Material Name" in older exports, "Material" in the tarif base
    name_col = "Material Name" if "Material Name" in m.columns else "Material"
    m["name_text"] = m[name_col].astype(str) if name_col in m.columns else ""

    # HS code structure
    code = digits(m["Most Common Code"])
    m["hs_raw"] = code
    m["hs_chapter"] = code.str[:2]
    m["hs_heading"] = code.str[:4]
    m["hs_sub"] = code.str[:6]
    m["hs_digits"] = code.str.len()
    m["hs_dotted"] = m["Most Common Code"].astype(str).str.contains(".", regex=False).astype(int)

    # Plant-level codes: disagreement is the strongest "worth a human logood" signal
    report_missing(m, HTS_COLS, "plant HTS")
    hts = present(m, HTS_COLS)
    if hts:
        pc = m[hts].apply(digits)
        pc = pc.where(pc.ne("") & pc.ne("0"))
        m["n_plant_codes"] = pc.nunique(axis=1)
        m["n_plants_with_code"] = pc.notna().sum(axis=1)
        m["n_plant_headings"] = pc.apply(lambda s: s.str[:4]).nunique(axis=1)
    else:
        m["n_plant_codes"] = m["n_plants_with_code"] = m["n_plant_headings"] = 0
    m["plant_codes_disagree"] = (m["n_plant_codes"] > 1).astype(int)

    # BOM chain context
    report_missing(m, LEVEL_COLS, "BOM chains")
    levels = present(m, LEVEL_COLS)
    if levels:
        firsts = m[levels].apply(first_value)
        m["chain_depth"] = firsts.ne("").sum(axis=1)
        m["chain_text"] = firsts.agg(" ".join, axis=1)
    else:
        m["chain_depth"] = 0
        m["chain_text"] = ""
    if "Chain_Path" in m.columns:
        cp = m["Chain_Path"].astype(str)
        m["n_chains"] = np.where(cp.str.strip() == "", 0, cp.str.count(MULTI_SEP.strip()) + 1)
    elif "Level 1 Name" in m.columns:
        # combine_data.py keeps only the cleaned levels (each product once):
        # count the distinct direct components instead
        l1 = m["Level 1 Name"].astype(str)
        m["n_chains"] = np.where(l1.str.strip() == "", 0, l1.str.count(MULTI_SEP.strip()) + 1)
    else:
        m["n_chains"] = 0
    m["has_chain"] = ((m["n_chains"] > 0) | (m["chain_depth"] > 0)).astype(int)

    # Direct components (older BOM_PerMaterial source), optional
    if "Direct_Count" in m.columns:
        m["direct_count"] = pd.to_numeric(m["Direct_Count"], errors="coerce").fillna(0)
    else:
        m["direct_count"] = 0
    m["log_direct_count"] = np.log1p(m["direct_count"])

    # Physical configuration
    report_missing(m, CFG_CAT_COLS + CFG_NUM_COLS, "configs")
    cfg_num = present(m, CFG_NUM_COLS)
    for c in cfg_num:
        m[f"num::{c}"] = to_number(m[c])
    m["has_cfg"] = (
        m[[f"num::{c}" for c in cfg_num]].notna().any(axis=1).astype(int) if cfg_num else 0
    )

    # Description shape
    name = m["name_text"]
    m["name_len"] = name.str.len()
    m["name_tgoodens"] = name.str.split().str.len().fillna(0)
    m["name_n_digits"] = name.str.count(r"\d")
    m["has_dimensions"] = name.str.contains(r"\d+\s*[xX]\s*\d+").astype(int)

    # Age
    if "MaterialCreatedOnDate" in m.columns:
        created = pd.to_datetime(m["MaterialCreatedOnDate"], errors="coerce")
        m["age_years"] = (pd.Timestamp("today") - created).dt.days / 365.25
        m["age_years"] = m["age_years"].fillna(m["age_years"].median())
    else:
        m["age_years"] = 0.0

    m["has_classification"] = (m["n_class_rows"] > 0).astype(int)
    m["is_active"] = (
        m["Material Status"].astype(str).str.strip().eq("Active").astype(int)
        if "Material Status" in m.columns else 0
    )
    # i report valuable but missing cols
    report_missing(m, HIER_COLS, "hierarchy")
    report_missing(m, CHAIN_CAT_COLS, "chain categoricals")
    return m


def build_matrix(m: pd.DataFrame) -> np.ndarray:
    """
    This function builds a weighted, schema-resilient feature matrix for the sampling.
    It combines optional categorical, numerical, flag, and tf-idf + svd text blocks, scaled and weighted
    per "WEIGHTS" into a single dense feature array X.
    """
    blocks = []

    # Here I define a helper funtion to scale numerical columns to [0,1]

    def scale(df: pd.DataFrame) -> np.ndarray:
        df = df.loc[:, df.notna().any()]
        # i return an empty 2d array if no columns have non-null values
        if df.shape[1] == 0:
            return np.empty((len(m), 0))
        a = df.to_numpy(float)
        # here, i compute the 1st and 99th percentiles per column, ignoring NaNs
        lo, hi = np.nanpercentile(a, 1, axis=0), np.nanpercentile(a, 99, axis=0)
        rng = np.where(hi - lo < 1e-9, 1.0, hi - lo)
        # i clip normalized values into a [0, 1] range
        a = np.clip((a - lo) / rng, 0, 1)
        med = np.nanmedian(a, axis=0)
        # finally, i replace remaining nans with each column's median value
        return np.where(np.isnan(a), med, a)

    def onehot(cols: list[str]) -> np.ndarray:
        # Creates one hot encodings of entries
        cols = present(m, cols)
        # i return an empty array if none of the requested columns exist
        if not cols:
            return np.empty((len(m), 0))
        # Multi-valued cells (several BOM chains) are represented by their
        # first value, the full set still reaches the text block.
        data = m[cols].apply(first_value)
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False)
        # /sqrt(2): one category mismatch contributes ~1 to squared distance,
        # same footing as a scaled numeric (Gower-ish).
        return enc.fit_transform(data) / np.sqrt(2)

    def wadd(a: np.ndarray, w: float, label: str) -> None:
        if a.shape[1] == 0:
            # i log and skip empty blocks that have zero feature columns
            print(f"block '{label}': no columns, skipped")
            return
        # /sqrt(#cols) so a wide block does not outvote a narrow one by width
        blocks.append(a * (w / np.sqrt(a.shape[1])))
        # here i print the block dimension count and the configured weights
        print(f"block '{label}': {a.shape[1]} dims, weight {w}")

    print("\nfeature blocks:")
    # I add the one-hot encoded columns below
    wadd(onehot(["hs_chapter", "hs_heading", "hs_sub"]), WEIGHTS["hs"], "hs")
    wadd(onehot(HIER_COLS), WEIGHTS["hier"], "hier")
    wadd(onehot(CHAIN_CAT_COLS), WEIGHTS["chain"], "chain")

    cfg_block = [onehot(CFG_CAT_COLS),
                 # i append scaled numeric configuration features to the config block
                 scale(m[[f"num::{c}" for c in present(m, CFG_NUM_COLS)]])]
    wadd(np.hstack(cfg_block), WEIGHTS["cfg"], "cfg")

    wadd(
        # i scale selected numeric material and chain metrics to [0, 1]
        scale(m[[
            "log_direct_count", "age_years", "name_len", "name_tgoodens",
            "name_n_digits", "n_plant_codes", "n_plants_with_code",
            "n_plant_headings", "n_class_rows", "n_class_chars", "hs_digits",
            "chain_depth", "n_chains",
        ]].astype(float)),
        WEIGHTS["num"], "num",
    )
    # boolean columns for flags block
    flag_cols = [
        "has_classification", "has_dimensions",
        "hs_dotted", "plant_codes_disagree", "has_chain", "has_cfg", "is_active",
    ]
    flags = m[flag_cols].astype(float)
    # i drop constant indicator columns that carry no variation
    flags = flags.loc[:, flags.nunique() > 1]          
    wadd(flags.to_numpy(), WEIGHTS["flags"], "flags")

    # Text: word 1-2 grams catch "Board", "Tube round", "Pressboard"; char 3-5
    # grams catch size patterns and DE/EN spelling variants. SVD compresses to
    # a dense block the distance metric can use.
    text = m["name_text"] + " " + m["chain_text"]
    if "Direct_Components" in m.columns:
        # Here I append truncated text of direct components when present
        text = text + " " + m["Direct_Components"].astype(str).str[:300]
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)
    # here the character n-gram tf=idf vectorization is done
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                           max_features=30000, sublinear_tf=True)
    tf = hstack([word.fit_transform(text), char.fit_transform(text)]).tocsr()
    # i cap the svd component count to stay below feature dimension count
    n_comp = min(60, tf.shape[1] - 1)
    emb = TruncatedSVD(n_components=n_comp, random_state=SEED).fit_transform(tf)
    # i do l2-normalization to each row embedding to its unit length
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    wadd(emb, WEIGHTS["name"], "name")

    X = np.hstack(blocks)
    # then i report the final combined matrix dims
    print(f"\nfeature matrix: {X.shape[0]:,} materials x {X.shape[1]:,} dims")
    return X

#### Here the straified and greedy k-center sampling is done

def kcenter_sample(X: np.ndarray, k: int, strata: pd.Series | None = None,
                   seed: int = SEED, preselected: list[int] | None = None,
                   eligible: np.ndarray | None = None) -> tuple[list[int], list[float]]:
    """
    This function does the k-center sampling and also takes into regard if some have already been selected.
    preselected: rows that are already in the sample (e.g. kept from an
        earlier review). They count as selected; only the remaining picks are
        chosen, and strata they already cover get no extra seed.
    eligible: boolean mask of rows that may be picked (default: all).
    """
    # i seed the range so the same inputs always give the same selection 
    rng = np.random.default_rng(seed)
    n = len(X)
    # i cap k at n, since i cannot select more points than exist
    k = min(k, n)
    selected: list[int] = []
    gaps: list[float] = []
    # i track each point's distance to its nearest already-selected point. It starts at infinity because nothing is selected yet
    mindist = np.full(n, np.inf)
    # i mark which points may still be picked. If no mask is passed, all are eligibile
    good = np.ones(n, bool) if eligible is None else np.asarray(eligible, bool).copy()

    def take(i: int) -> None:
        # gap = distance to the already-selected set at the moment of picking.
        # Monotonically decreasing in the fill phase: a direct readout of when
        # extra samples stop adding new coverage.
        # i record inf for the first pick, since there is no set to measure against
        gaps.append(float(mindist[i]) if selected else float("inf"))
        selected.append(int(i))
        # i remove the point from the pool so i never pick it twice
        good[i] = False
        # i update every point's nearest-selected distance with the new point
        np.minimum(mindist, np.linalg.norm(X - X[i], axis=1), out=mindist)
    # i take the forced picks first, so everything after is measured against them
    for i in preselected or []:
        take(int(i))
    # i remember which strata the preselected points already cover, so i do not seed them
    covered = set(strata.iloc[selected]) if strata is not None else set()

    if strata is not None:
        # One seed per stratum, rarest strata first, so small HS headings are
        # not lost to the maximin criterion.
        groups = sorted(strata.groupby(strata).groups.items(), key=lambda kv: len(kv[1]))
        # i skip strata that are already covered
        groups = [(g, idx) for g, idx in groups if g not in covered]
        n_strata = len(groups)
        # i warn when there are more strata then budget, since i can only seed the rarest k
        if n_strata > k:
            print(f"NOTE: {n_strata} HS headings > K={k}; the rarest {k} are seeded")
        for _, idx in groups:
            # i stop as soon as the budget is used up
            if len(selected) >= k:
                break
            # i restrict myself to eligible and not yet selected members of this stratum
            cand = np.asarray(idx)
            cand = cand[good[cand]]
            if not len(cand):
                continue
            if not selected:
                # with nothing selected, distances are meaningless, so i pick at random
                take(cand[rng.integers(len(cand))])
            else:
                # otherwise i pick the member farthest from everything selected so far
                take(cand[np.argmax(mindist[cand])])
    # if no stratum or preselection gave gave me a start, i begin with a random eligible point
    if not selected:
        take(rng.choice(np.flatnonzero(good)))
    # fill phase (maximin): i repeatedly pick the eligible point farthest from the selected set, until I reach k or run
    # out of eligible points. I mask ineligible points with -inf so argmax never returns them
    while len(selected) < k and good.any():
        take(int(np.argmax(np.where(good, mindist, -np.inf))))

    return selected, gaps

#### Finally the review sheet is computed


def build_review(sample: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """
    this function builds the review table for the sampled materials
    """
    # i aggregate every col except the key, since the key becomes the group label
    cols = [c for c in raw.columns if c != "Material ID"]
    # i keep only the raw rows of sampled materials and collapse the rows of each material into one,
    # merging duplicate values with join_distinct
    full = (raw[raw["Material ID"].isin(sample["Material ID"])]
            .groupby("Material ID")[cols].agg(join_distinct))
    # i join onto the sample's id col so the output keeps the sample's row order, then reorder the cols to match the raw layout
    review = sample[["Material ID"]].join(full, on="Material ID")[list(raw.columns)]
    # i normalize numeric cols, bc aggregation may have turned ther cells into joined strings
    for c in review.columns:
        if is_numeric_col(c):
            review[c] = review[c].map(cell_number)
    return review.reset_index(drop=True)


def write_workbook(review: pd.DataFrame, summary: pd.DataFrame, cov: pd.DataFrame) -> None:
    """
    the function writes the review workbook to out with 3 sheets:
    1. sample_k: the review table
    2. summary
    3. coverage
    """
    # openpyxl imported here, since they are only needed locally
    from openpyxl.styles import Border, Font, Side
    from openpyxl.utils import get_column_letter
    # i make sure the output folder exists before writing anything
    OUT.parent.mkdir(parents=True, exist_good=True)
    # i write to a temp file next to the target, so the final move stays on the same filesystem and replaces the old file in one step
    tmp = OUT.with_name(OUT.name + ".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as xl:
        review.to_excel(xl, sheet_name=f"sample_{K}", index=False)
        ws = xl.sheets[f"sample_{K}"]
        for j, col in enumerate(review.columns, start=1):
            # i style the header cell: bold, with with bottom line
            head = ws.cell(1, j)
            head.font = Font(bold=True)
            head.border = Border(bottom=Side(style="thin"))
            # sizing each col to longest value + padding and capped
            longest = max([len(str(col))] + [len(str(v)) for v in review[col] if not empty(v)])
            ws.column_dimensions[get_column_letter(j)].width = min(longest + 2, MAX_COL_WIDTH)
        # freeze
        cols = list(review.columns)
        frozen = cols.index(FREEZE_THROUGH) + 1 if FREEZE_THROUGH in cols else 2
        ws.freeze_panes = f"{get_column_letter(frozen + 1)}2"
        # filter over whole used range so the reviewer can sort and filter 
        ws.auto_filter.ref = ws.dimensions
        # write 
        summary.to_excel(xl, sheet_name="summary", index=False)
        cov.to_excel(xl, sheet_name="coverage", index=False)
    tmp.replace(OUT)


def main() -> None:
    # no file overwritten, without the optional command line arg
    if OUT.exists() and "--overwrite" not in sys.argv:
        sys.exit(f"{OUT} already exists and may hold review work (colours, comments).\n"
                 "Rename it first, or run with --overwrite to replace it.")
    # i load the material master (m) and the raw rows (raw) from the source file
    m, raw = load_materials(SRC)
    # i compute the raw row count (non deduplicated version of m)
    n_rows = len(raw)
    # derive the features i sample on, then turn them into a numeric matrix
    m = add_features(m)
    X = build_matrix(m)
    # here, i pick k materials with k-center sampling, stratified by hs heading and keep the novelty gap of each pick
    idx, gaps = kcenter_sample(X, K, strata=m["hs_heading"])
    sample = m.iloc[idx].copy()
    # i store the pick order and the novelty gap as the first two cols, so the reviewer can see how each material was chosen
    sample.insert(0, "pick_order", range(1, len(idx) + 1))
    sample.insert(1, "novelty_gap", np.round(gaps, 4))
    # full raw rows of sampled materials for review sheet
    review = build_review(sample, raw)

    # ---- diagnostics: does the sample actually cover the population? -------
    def coverage(col: str) -> pd.DataFrame:
        # how often each value of col occurs in population and in sample, using first value of multi-valued cells.
        pop_vals = first_value(m[col])
        smp_vals = first_value(sample[col])
        pop = pop_vals.value_counts()
        smp = smp_vals.value_counts()
        out = pd.DataFrame({
            "population_n": pop,
            "population_pct": (pop / len(m) * 100).round(2),
            # align sample counts to the population's values, so values the sample missed show up as 0 instead of dissapearing
            "sample_n": smp.reindex(pop.index).fillna(0).astype(int),
        })
        out.index.name = "value"
        # i return it in long format with the feature name, so all features stack into one table
        return out.reset_index().assign(feature=col)
    # i only check the cols that exist in this file, since not every export has all of them
    cov_cols = present(m, [
        "hs_chapter", "hs_heading", "Material Group", "Material State",
        "PH2 Text", "PH3 Text", "Class", "Level 1 Name", "Material Status",
    ])
    # i stack the per-feature tables and fix the col order for the sheet
    cov = pd.concat([coverage(c) for c in cov_cols], ignore_index=True)[
        ["feature", "value", "population_n", "population_pct", "sample_n"]
    ]
    # i build the summary as (metric, value) rows. 
    rows = [
        ("materials in file", len(m)),
        ("rows in file", n_rows),
        ("sample size", len(sample)),
        ("HS headings in population", m["hs_heading"].nunique()),
        ("HS headings in sample", sample["hs_heading"].nunique()),
        ("HS chapters in population", m["hs_chapter"].nunique()),
        ("HS chapters in sample", sample["hs_chapter"].nunique()),
        ("distinct full codes in population", m["hs_raw"].nunique()),
        ("distinct full codes in sample", sample["hs_raw"].nunique()),
    ]
    # i add the same population vs sample comparison for the categorical cols
    for col in present(m, ["PH4 Text", "Material State", "Class", "Level 1 Name"]):
        rows += [(f"{col} values in population", first_value(m[col]).nunique()),
                 (f"{col} values in sample", first_value(sample[col]).nunique())]
    # here i count how many sampled materials have data quality flags or extra data
    rows += [
        ("sample with plant code disagreement", int(sample["plant_codes_disagree"].sum())),
        ("sample with configuration data", int(sample["has_cfg"].sum())),
        ("sample with BOM chain", int(sample["has_chain"].sum())),
    ]
    # pdist avoids building a K x K x dims array (300 x 300 x ~1000 floats)
    # i compute the pairwise dists within the sample as a spread check:
    # a small minimum would mean near-duplicates were picked
    pair = pdist(X[idx])
    rows += [("min pairwise distance in sample", round(float(pair.min()), 4)),
             ("mean pairwise distance in sample", round(float(pair.mean()), 4)),
             # i report the last gap as a saturation check: a small value means more samples would add little coverage
             ("novelty gap at last pick", round(gaps[-1], 4))]
    # i use dtype=object so counts and rounded floats keep their native formatting
    summary = pd.DataFrame(rows, columns=["metric", "value"], dtype=object)
    # write workbook and print summary
    write_workbook(review, summary, cov)
    print("\n" + summary.to_string(index=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()