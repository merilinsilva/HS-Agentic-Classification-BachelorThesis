"""
This script turns one product into the text the LLM sees, depending on the current condition
    A: description only
    B: A + product hierarchy and characteristics
    C: B + bill of materials (BOM)
Labels, plant codes and material never appear in the text, so they are masked
"""

#######IMPORTS
import re
import pandas as pd
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from harness.masking import mask
##############

conditions = ("A", "B", "C")

# Condition B needs product hierarchy, so I define the needed cols
ph_cols = [f"PH{i} Text" for i in range(1, 6)]

# And it needs the textual characteristics
text_characteristics = {
    "Grade": ["Grade"],
    "Class": ["Class"],
    "Brand": ["Brand Name"],
    "Colour": ["Paper colour"],
    "Core": ["Core"],
}

# Numeric measurements: can't contain a tariff code, so they aren't masked
numeric_characteristics = {
    "Thickness (mm)": ["TH (mm)"],
    "Length (mm)": ["L (mm)"],
    "Width (mm)": ["W (mm)"],
    "Grammage (g/m2)": ["Grammage (g/m2)"],
    "Net weight (kg)": ["Weight net (kg)"],
    "Gross weight (kg)": ["Weight gross (kg)"],
    "Roll length (m)": ["L (m)"],
    "Inner / outer diameter (mm)": ["DI (mm)", "DO (mm)"],
}
# Added with AI afterwards
def number(row, col: str) -> str:
    """
    This function returns a numeric cell as a clean number ('6400.00' -> '6400', '1.50' -> '1.5'),
    and "" for empty cells. Non-numeric values are returned as they are.
    """
    v = value(row, col)
    if not v:
        return ""
    try:
        return f"{float(v):g}"
    except ValueError:
        return v

# Now for condition C, I add the BOM level cols
bom_cols = [f"Level {i} Name" for i in range(1, 7)]
# To avoid context overflow
bom_max_chars = 400


def value(row:str, col:str) -> str:
    """
    This function returns a cleaned value of a cell etc and "" for empty cells
    """
    if col not in row or pd.isna(row[col]):
        return ""

    v = str(row[col]).strip()
    return "" if v.lower() in ("", "nan", "none", "-", "--", "n/a") else v


def condition_a(row) -> list[str]:
    """
    Adds Material descriptions in different languages
    """
    description_cols = {
        "Description (EN)": "Material",
        "Description (DE)": "MATERIAL_D",
        "Description (FR)": "MATERIAL_F",
        "Description (UKR)": "MATERIAL_UKR",
    }

    lines = []
    seen = set()

    for label, col in description_cols.items():
        text = value(row, col)
        if not text: # empty
            continue

        # Here I compare case and whitespace insensitive elements and count them as the same
        key = " ".join(text.lower().split())
        if key in seen:
            continue
        seen.add(key) # Not yet seen

        lines.append(f"{label}: {mask(text)}")

    # Fallback, so that condition A isnt empty
    if not lines:
        lines.append('Description: (none)')
    return lines

def condition_b(row) -> list[str]:
    """
    This function addds the product hierarchy as one path and each filled characteristic.
    """
    lines = []

    # Product hierarchy
    path = " > ".join(val for val in (value(row, c) for c in ph_cols) if val)

    if path:
        lines.append(f"Product Hierarchy: {mask(path)}")

    # text Characteristics
    for label, cols in text_characteristics.items():
        vals = [value(row, c) for c in cols]
        # At least one characteristic isnt empty
        if any(vals):
            lines.append(f"{label}: {mask(' / '.join(v or '-' for v in vals))}")

    # numeric characteristics = no masking
    for label, cols in numeric_characteristics.items():
        vals = [number(row, c) for c in cols]
        if any(vals):
            lines.append(f"{label}: {' / '.join(v or '-' for v in vals)}")

    return lines

def condition_c(row) -> list[str]:
    """
    This condition adds BOM, one line per level.
    Level 1 = direct components, higher levels = components of components
    """
    lines = []
    for i, col in enumerate(bom_cols, 1):
        v = value(row, col)
        if not v:
            continue
        # Longer BOM levels are capped at component boundary, so that it isnt capped randomly
        if len(v) > bom_max_chars:
            v = v[:bom_max_chars].rsplit(" | ", 1)[0] + " | ..."
        lines.append(f"BOM level {i}: {mask(v)}")

    if lines:
        # A short header so the LLM know how to read them
        lines.insert(0, "Bill of materials (level 1 = direct components)")

    return lines

def serialize(row, condition:str) -> str:
    """
    This function uses the functions above to create the text for one material and one condition.
    """
    if condition not in conditions:
        raise ValueError(f"Conditions must be {conditions}")
    lines = condition_a(row)
    if condition in ("B", "C"):
        lines += condition_b(row)
    if condition == "C":
        lines += condition_c(row)
    return "\n".join(lines) # Level per line


def leakage_check(text :str, row) -> list[str]:
    """
    This function uses mask to check that the llm sees no variation of a specific tarif code or id that is from that material.
    It returns a list of problems: empty list = clean text
    """
    leaks = []

    # Check for label
    label = value(row, "label")
    if label:
        for form in (label, f"{label[:4]}.{label[4:]}"):
            if re.search(rf"(?<!\d){re.escape(form)}(?!\d)", text):
                leaks.append(f"label {form}")

    # Check plant code appearance only real codes (>= 6 digits), in 8-digit, HS-6 and dotted form
    for col in [c for c in row.index if c.startswith("HTS_")]:
        digits = re.sub(r"\D", "", value(row, col))
        if len(digits) < 6:
            continue                                   # empty or placeholder, nothing to leak
        for form in {digits, digits[:6], f"{digits[:4]}.{digits[4:6]}"}:
            if re.search(rf"(?<![\d.]){re.escape(form)}(?![\d.])", text):
                leaks.append(f"plant code {form} ({col})")

    # Check for material's own id
    mat_id = value(row, "Material ID")
    if mat_id and mat_id in text:
        leaks.append(f"material ID {mat_id}")

    return leaks

def serialize_set(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    """ 
    This function serializes a whole set for one condition and runs leak checks.

    It returns a table with Material ID, condition, text and number of characters (for input cost)
    """

    final_list = []

    for _, row in df.iterrows():
        text = serialize(row, condition)
        leaks = leakage_check(text, row)

        if leaks:
            print(f"LEAK {row['Material ID']} ({condition}): {leaks}")

        final_list.append({"Material ID": row["Material ID"], "condition": condition, "text": text, "n_chars": len(text), "leaks": leaks})

    return pd.DataFrame(final_list)

if __name__ == "__main__":
    # here I set some tests to see if the script works as intended
    from harness.sap_loader import load_all

    sets = load_all()
    gold = sets["gold"]

    # I display the three conditions for two materials
    for i, row in gold.head(2).iterrows():
        for cond in conditions:
            print(f"\n {row['Material ID']} | condition {cond}")
            print(serialize(row, cond))

    # Now I serialize all sets and conditions, which comes with a leak check and text length analytics per condition
    for s_name, df in sets.items():
        for cond in conditions:
            s = serialize_set(df, cond)
            print(f"{s_name} {cond}: {len(s)} text, {s['leaks'].map(bool).sum()} with leaks, median {s['n_chars'].median():.0f} chars, max {s['n_chars'].max()}")