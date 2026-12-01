"""
This script prepares the outputs for the qualitative error analysis, with:
-   an automatic error category per wrong decision
-   tool-use flags from the step logs
-   if the correct code appeared in the tool result
-   recall@k of search_nomenclature, as an upper bound for the fixed pipeline
-   an excel sheet for qualitative coding, filled by hand
"""

#####IMPORTS
import json
import re
from collections import Counter
import sys
from pathlib import Path

import pandas as pd

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from evaluation.data import load_steps, hs6
############

# this finds hs codes inside tool results
code_pattern = re.compile(r"(?<!\d)(\d{4})\.?(\d{2})(?!\d)")

def error_category(r) -> str:
    """
    This function gives each decision a category.
    E.g. if it fails at chapter level then the product is misunderstood, a 
    wrong heading or subheading in the correct chapter is wrong locating of the tariff
    """
    if r["no_decision"]:
        return "no_decision"
    if r["correct"]:
        return "correct"
    # Code not in '22 nomenclature
    if r["invalid"]:
        return "invalid_code"
    if not r["correct_ch"]:
        return "wrong_chapter"
    if not r["correct_hd"]:
        return "wrong_heading"
    return "wrong_subheading"

# Here i define the failure mapping inspired Grainger's paper
grainger = {
    "wrong_chapter": "understanding the product",
    "wrong_heading": "locating in the tariff",
    "wrong_subheading": "locating in the tariff (GRI 6)",
    "invalid_code": "locating in the tariff (code not in HS 2022)"
}

def code_in(text) -> set[str]:
    """
    This function returns all HS6 that appear in a tool results
    """
    return {a + b for a,b in code_pattern.findall(str(text))}

def digits(code) -> str:
    """
    This function keeps only the digits of a code returned by a tool (any level: chapter, heading, subheading)
    and pads a missing leading zero, so that it can be prefix-matched against the HS6 label
    """
    d = re.sub(r"\D", "", str(code))
    return "0" + d if len(d) % 2 == 1 else d

def tool_use(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every (run, material) of the llm systems flags from the step log:
    -   label_seen: the correct code apppeared in some tool result
    -   first_search_rank: rank of the correct code in the first search_nomenclature result, matched at the level
        of the returned codes (the agent usually searches headings first, so its rank refers to the HS4 heading)
    -   first_search_level: level argument of the first search_nomenclature call (default subheading)
    -   notes_checked: get_notes was called for the chapter of the final top1
    -   code_verified: get_code was called for the final top1
    -   tool_errors: tool results containing errors
    -   repeated_calls: identical tool calls made more than once
    """

    rows = []

    # Only llm systems have steps, and one step file is read by run
    for run_id, g in df[df["mode"].isin(["agent", "pipeline"])].groupby("run_id"):
        steps = load_steps(run_id)
        if steps.empty or "kind" not in steps:
            continue
        calls = steps[steps["kind"] == "tool_call"]

        for _, r in g.iterrows():
            # I get all the tool calls of this material
            c = calls[calls["unit_id"] == r["unit_id"]]

            seen, rank, level, errors = set(), None, None, 0
            for _, call in c.iterrows():
                result = str(call.get("result", ""))

                # I collect every code the system was shown
                seen |= code_in(result)

                # error key in tool result = malformed
                if '"error"' in result:
                    errors += 1

                if call.get("name") == "search_nomenclature" and rank is None and isinstance(r["label"], str):
                    a = call.get("arguments")
                    level = a.get("level", "subheading") if isinstance(a, dict) else "subheading"
                    try:
                        # the codes can be headings (4 digits) or subheadings (6 digits), so the label is
                        # prefix-matched at the level of the returned code instead of converting to hs6
                        found = [digits(x["code"]) for x in json.loads(result).get("results", [])]
                        rank = next((i for i, code in enumerate(found, start=1) if code and r["label"].startswith(code)), 0)
                    except (json.JSONDecodeError, AttributeError, TypeError, KeyError):
                        # malformed or error results count as a search without the correct code
                        rank = 0

            # (tool name, arguments) per call; identical pairs mean repeated calls
            args = [(call.get("name"), json.dumps(call.get("arguments"), sort_keys=True)) for _, call in c.iterrows()]

            # chapters whose notes were requested or codes checked
            notes_ch = {str(a.get("chapter", "")).zfill(2)[:2] for a in c[c["name"] == "get_notes"]["arguments"]
                        if isinstance(a, dict)
                        }
            verified = {
                hs6(a.get("code")) for a in c[c["name"] == "get_code"]["arguments"] if isinstance(a, dict)
            }

            rows.append(
                {
                    "run_id": run_id,
                    "unit_id": r["unit_id"],
                    "n_tool_calls": len(c),
                    "label_seen": r["label"] in seen if isinstance(r["label"], str) else None,
                    "first_search_rank": rank or None,
                    "first_search_level": level,
                    "notes_checked": isinstance(r["top1"], str) and r["top1"][:2] in notes_ch,
                    "code_verified": isinstance(r["top1"], str) and r["top1"] in verified,
                    "tool_errors": errors,
                    "repeated_calls": sum(n - 1 for n in Counter(args).values() if n > 1)
                }
            )
    return pd.DataFrame(rows)

def error_table(df: pd.DataFrame, tools: pd.DataFrame) -> pd.DataFrame:
    """
    This function computer for each system at repetition 0, the share of each error category,
    and two shares among the wrong answers that separate retrieval failures from decision failures
    """
    x = df[df["rep"] == 0].copy()
    x["category"] = x.apply(error_category, axis=1)

    # share of each category per system, each row sums to 1
    # crosstab computes a frequency table showing how two or more categorical vars cross-tabulate against each other in pandas
    out = pd.crosstab(x["system"], x["category"], normalize="index")

    if not tools.empty:
        # Only the wrong decisions, with their tool-use flags
        w = x[~x["correct"]].merge(tools, on=["run_id", "unit_id"], how="inner")
        if len(w):
            # wrong result, yet correct one was once at least in the tool calls
            out["wrong_but_label_seen"] = w.groupby("system")["label_seen"].mean()
            out["wrong_notes_not_checked"] = 1 - w.groupby("system")["notes_checked"].mean()
    return out.round(4)

def retrieval_recall(tools: pd.DataFrame, df: pd.DataFrame, ks=(1, 3, 5, 8)) -> pd.DataFrame:
    """
    Computes the recall@k of the first search per material (pipeline = only search), which is the upper
    bound for the pipeline, if the correct code isnt in the candidates, the pipeline can only find it from
    its own knowledge.
    The rank is matched at the level of the returned codes, so for systems whose first search is at heading
    level (share_first_search_heading close to 1, i.e. the agents) the recall refers to the HS4 heading,
    for the pipeline to the HS6 subheading.
    All repetitions are pooled (as in the notebook), so n = materials x repetitions.
    -   label_seen_anywhere: the correct code appeared in any tool result
    """
    t = tools.merge(df[["run_id", "unit_id", "system", "rep", "correct"]], on=["run_id", "unit_id"])
    rows = []
    for s, g in t.groupby("system"):
        rank = g["first_search_rank"]
        rows.append({
            "system": s, "n": len(g),
            "share_first_search_heading": float((g["first_search_level"] == "heading").mean()),
            # this is the share of materials whose label is within the first k results
            **{f"recall@{k}": float(((rank > 0) & (rank <= k)).mean()) for k in ks},
            "label_seen_anywhere": g["label_seen"].mean(),
            # final hs6 accuracy, to compare the retrieval with the decision
            "hs6_accuracy": g["correct"].mean()
        })
    return pd.DataFrame(rows).set_index("system").round(4)

def qualitative_sheet(df: pd.DataFrame, tools:pd.DataFrame, path, per_system: int = 30, seed: int = 0):
    """
    This function exports wrong decisions, by taking a random sample per system, to excel for qualitative coding.
    Each row shows the material text, the system's and the expert's reasoning side by side.
    The empty columns are filled in by hand: HSCodeComp failure mode, Grainger part, comment.
    """
    ## imports from other models
    from harness.sap_loader import load_all
    from harness.serialize import serialize

    # here, the sap rows per split, indexed by the material id
    # one row per material, so that .loc returns a row and not a table for duplicated silver materials
    sap = {s: d.drop_duplicates("Material ID").set_index("Material ID") for s, d in load_all().items()}

    # extracted wrong decisions of the first repetition
    x = df[(df["rep"] == 0) & ~df["correct"]].copy()
    x["category"] = x.apply(error_category, axis=1)

    # here i take a random sample of the wrong decisions per system with a fixed seed for reproducibility
    x = pd.concat([g.sample(min(len(g), per_system), random_state=seed) for _, g in x.groupby("system")])

    # here i add the tool-use flags
    if not tools.empty:
        x = x.merge(tools, on=["run_id", "unit_id"], how="left")

    def material_text(r):
        """
        This function gets the exact text the system saw for the given material
        """
        try:
            return serialize(sap[r["split"]].loc[r["unit_id"]].rename(None), r["condition"])
        except Exception:
            return ""

    def expert(r, col):
        """
        Returns one expert reasoning per column
        """
        try:
            return sap[r["split"]].loc[r["unit_id"]].get(col)
        except Exception:
            return None

    out = pd.DataFrame(
        {
            "system": x["system"], "run_id": x["run_id"], "unit_id": x["unit_id"],
            "material_text": x.apply(material_text, axis=1),
            "label": x["label"], "prediction": x["top1"], "confidence": x["top1_conf"],
            "auto_category": x["category"], "grainger_auto": x["category"].map(grainger),
            "label_seen": x.get("label_seen"), "notes_checked": x.get("notes_checked"),
            "system_justification": x["justification"], "system_notes": x["notes_cited"].astype(str),
            "expert_gri_notes": x.apply(lambda r: expert(r, "gold_gri_notes"), axis=1),
            "expert_justification": x.apply(lambda r: expert(r, "gold_justification"), axis=1),
            # This if filled manually
            "failure_mode": "", "grainger_part": "", "comment": "",
        }
    )
    out.to_excel(path, index=False)
    return out