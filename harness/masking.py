"""
This script masks any tariff code-like elements in material information and logs them, so that the LLM does not just copy-paste the tariff code. 
"""

#######IMPORTS
import re
import pandas as pd
import sys
from pathlib import Path

# Sometimes I had the problem that the file of tools, weren't found so I add the project root directory (BachelorThesis_Code) to Python's path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from harness.sap_loader import load_all
##############

# Here, I define with what codes should be replaced
mask_token = "[code]"

# Here, I define possible patterns
patterns = {
    # dotted codes, ?<! is a negative lookbehind assertion that matches any position ina string that is not immediately preceded by a digit or dot
    # So it checks the character behind the current cursor position
    "dotted": re.compile(r"(?<![\w.\-/])\d{4}\.\d{2}(?:\.\d{2}){0,2}(?![\w.\-/])"),
    # codes with spaces
    "spaced": re.compile(r"(?<![\w.\-/])\d{4} \d{2} \d{2}(?: \d{2})?(?![\w.\-/])"),
    # continuous codes. 6/8/10-digit codes, only as a standalone token: no letter, digit, "_" or "." directly
    # before or after (so 'MP148759' and '231222W1015' stay, which are article/batch numbers)
    "continuous": re.compile(r"(?<![\w.\-/])\d{6}(?:\d{2}){0,2}(?![\w.\-/])"),
    # Codes in headings when announced, so as to not match decimals
    # Regex:
    #   (?i) case insensitive modifier
    #   \b word boundary
    #   ?: makes the regex engine group the items in the parenthesis together but not save the results in memory
    "heading": re.compile(r"(?i)\b(?:heading|hs|tariff|customs|cn|zolltarif|tarif)\s*(?:no\.?|code|nr\.?)?\s*:?\s*\d{2}\.\d{2}\b")
}

def masking_logging(entry_text:str) -> tuple[str, list[tuple[str, str]]]:
    """
    This function masks matching code patterns in a given text and returns (pattern name, matched string).
    """
    # Handle empty fields
    if pd.isna(entry_text) or str(entry_text).strip() == "":
        return "", []

    string = str(entry_text)
    matched = []

    # I had to define a specific order so that longer/specific patterns come first and the fallback is more ambiguous ones
    for name in ["heading", "dotted", "spaced", "continuous"]:
        # I return every match in string one by one as a match object from left to right
        for match_object in patterns[name].finditer(string):
            matched.append((name, match_object.group()))
        # here I substitute the code with the mask
        string = patterns[name].sub(mask_token, string)

    return string, matched

def mask(entry_text: str) -> str:
    """
    This function masks a text and returns solely the masked text so that serialize.py can used it.
    """
    return masking_logging(entry_text)[0]

# allowed columns for the LLM
text_cols = (["Material", "Material_D", "Material_F", "MATERIAL_UKR", "Material Group", "Brand Name",
              "Grade", "Class", "Core", "Paper colour"]
              + [f"PH{i} Text" for i in range(1, 6)]
              + [f"Level {i} Name" for i in range(1, 7)]
              )

def masking_analysis(df: pd.DataFrame, cols: list[str] = text_cols) -> pd.DataFrame:
    """
    This function runs masking over the text columns of a set and reports:
        - how many materials had 1+ masked string
        - every hit with material, column and and matched string to check for false positives
    
    serialize.py masks again when building the LLM text.
    """
    # I initialize an empty list that collects one dict per masked string across all materials
    rows = []
    # Now I go through every row of the set, _ is the row index
    for _, r, in df.iterrows():

        # I check every text col that reaches the LLM
        for col in cols:
            # I skip cols that arent in the split, such as language columns that are missing in a file
            if col not in df:
                continue
            # I mask the cell's text, the masked text (_) is ignored
            # Only the list of hits is retained -> ("dotted", "4808.10")
            _, hits = masking_logging(r[col])

            # I turn each hit into one row of the analytics, with where it was found and what was matched
            # where a cell with 2 codes produces 2 rows and a cell with no codes produces none
            for pattern, match in hits:
                rows.append({"Material ID": r["Material ID"], "column": col, "pattern": pattern, "match": match, "text": r[col]})
    # here i convert the list of dicts into a table, one row per masked string
    hits = pd.DataFrame(rows, columns=["Material ID", "column", "pattern", "match", "text"])
    # I count the distinct materials with at least one hit
    n_units = hits["Material ID"].nunique()
    print(f"Materials with masked strings: {n_units} of {len(df)} ({n_units / max(len(df), 1):.1%})")
    # If there are hits: I count them per column and pattern
    if len(hits):
        print(hits.groupby(["column", "pattern"]).size().to_string())
    # Hit table
    return hits

if __name__ == "__main__":
    # Here I do some quick tests to see if the script works (examples were suggested by Claude)
    tests = [
        "Pressboard sheet HS 4808.10 for transformers",      # -> masked
        "Paper EK410-1100 76X280X1100 mm",                    # -> unchanged (dimensions)
        "Board 4006 1.50x6430x500",                           # -> unchanged (grade, thickness)
        "Insulating part, customs code 85479000",             # -> masked
        "Tariff no. 48.08, crepe paper",                      # -> masked (announced heading)
        "Lead tube metal 90° 120 x 1107/428 IJM",             # -> unchanged
        "Component 000000000004001232",                       # -> unchanged (18-digit internal ID)
        "Thickness 12.50 mm",                                 # -> unchanged (decimal)
        "CN 4808 10 00 crepe kraft",                          # -> masked
    ]

    for t in tests:
        masked, hits = masking_logging(t)
        print(f"{t!r:55} -> {masked!r} {hits}")

    # And now I show the real data stats
    splits = load_all()
    for split, df in splits.items():
        print(f"##### {split} #####")
        hits = masking_analysis(df)
        # If there are any masked hits
        if len(hits):
            print(hits[["Material ID", "column", "match"]].head(20).to_string(index=False))