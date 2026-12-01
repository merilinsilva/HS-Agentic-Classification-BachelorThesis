"""
This script takes all the logged runs under runs/ and puts them into one table for the evaluation:
the format is one row per (run, material), with the prediction, the label, and the run's configuration.
Pipeline, agent and baseline are logged in the same format and loaded the same way 
"""

#######IMPORTS
import json
import re
from pathlib import Path
import pandas as pd
##############

# paths
base_dir = Path(__file__).resolve().parent.parent
runs_dir = base_dir / "runs"

# Here, I define the system setting
config_keys = ["mode", "model", "condition", "split", "workflow", "web", "knn", "rewrite", "prompt_hash", "tips"]

def hs6(code) -> str | None:
    """
    This function takes any hs code format and extracts the 6 digit string
    """
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return None
    # remove any nondigit symbols such as dots
    d = re.sub(r"\D", "", str(code))
    # Add any missing zeros
    if len(d) % 2 == 1:
        d = "0" + d
    return d[:6] if len(d) >= 6 else None

def system_name(conf: dict) -> str:
    """
    This function returns a short readable name for a system, such as 'agent|gpt|B|workflow'
    These are then used as row label in all tables and plots 
    """
    name = f"{conf.get('mode')}|{conf.get('model')}|{conf.get('condition')}"
    # Here I check for any optional vars
    for flag in ('workflow', "web", "knn", "tips"):
        if conf.get(flag):
            name += f"|{flag}"
    if conf.get("mode") == 'pipeline' and conf.get('rewrite') is False:
        name += "|raw-query"
    return name

def load_runs(split: str | None = None, run_ids: list[str] | None = None) -> pd.DataFrame:
    """
    This function reads the runs into a table and each row is one material in one run
    """
    rows = []
    # here i go through each run folder, also inside subfolders of runs/
    # (sorted by folder name = timestamp, so that the order of runs is the order it was made)
    for conf_path in sorted(runs_dir.rglob("config.json"), key=lambda p: p.parent.name) if runs_dir.exists() else []:
        d = conf_path.parent
        dec_path = d / "decisions.jsonl"
        # I skip folders that arent complete runs
        if not (conf_path.exists() and dec_path.exists()):
            continue
        cfg = json.loads(conf_path.read_text(encoding='utf-8'))
        # I only consider requested runs and only one split = optional
        if run_ids and cfg["run_id"] not in run_ids:
            continue
        if split and cfg.get("split") != split:
            continue 

        # i go through the json lines in the decisions.jsonl (one material per line)
        for line in dec_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)

            # empty collection if decision is empty or invalid
            dec = r.get("decision") or {}
            top3 = dec.get("top3") or []

            rows.append(
                {
                    # run and system of row
                    "run_id": cfg["run_id"],
                    "system": system_name(cfg),
                    "config_id": "|".join(str(cfg.get(k)) for k in config_keys),
                    **{k: cfg.get(k) for k in ("mode", "model", "condition", "split", "workflow", "web", "knn", "tips")},

                    # material and evaluation target
                    "unit_id": r["unit_id"],
                    "label": hs6(r.get("label")),

                    # predictions
                    "top3": [hs6(c["code"]) for c in top3],
                    "top3_conf": [float(c["confidence"]) for c in top3],
                    "top1": hs6(top3[0]["code"]) if top3 else None,
                    "top1_conf": float(top3[0]["confidence"]) if top3 else None,

                    # the decision criteria
                    "defer": bool(dec.get("defer", False)),
                    "forced": bool(r.get("forced", False)),
                    "n_steps": r.get("n_steps"),
                    "error": r.get("error"),
                    # CRITIC check resends
                    "n_verifications": r.get("n_verifications"),

                    # cost and speed
                    "cost_usd": r.get("cost_usd"),
                    "latency_s": r.get("latency_s"),
                    "prompt_tokens": r.get("prompt_tokens"),
                    "completion_tokens": r.get("completion_tokens"),
                    "reasoning_tokens": r.get("reasoning_tokens"),

                    # The reasoning used in LLM systems
                    "gri_applied": dec.get("gri_applied"),
                    "notes_cited": dec.get("notes_cited"),
                    "justification": dec.get("justification")
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # a material that was processed twice in one run (duplicate rows in the silver sample) is counted once
    n = len(df)
    df = df.drop_duplicates(["run_id", "unit_id"], keep="first")
    if len(df) < n:
        print(f"{n - len(df)} duplicate (run, material) rows dropped")

    # repetition number of each run within its system (0, 1, 2, in the order the runs were made).
    # This is grouped by system and not by config_id: config_id contains the prompt hash, so when a prompt
    # changed between repetitions, every repetition became 'rep 0' and was counted several times in the tests.
    order = df.drop_duplicates("run_id")[["system", "run_id", "config_id"]]
    order["rep"] = order.groupby("system").cumcount()
    # warn if the repetitions of one system did not run with the same prompt / settings
    mixed = order.groupby("system")["config_id"].nunique()
    for s in mixed[mixed > 1].index:
        print(f"WARNING: repetitions of {s} differ in their configuration (e.g. prompt hash): {order[order['system'] == s]['run_id'].tolist()}")
    return df.merge(order[["run_id", "rep"]], on="run_id")

def attach_reference(df: pd.DataFrame) -> pd.DataFrame:
    """
    This function adds per material what the evaluation compares against beyond the label:
    -   accepted: all codes expert accepted (gold: top 1-3, silver: label)
    -   consensus: plant majority code
    -   plant_codes: hs6 code of every plant
    -   agreement: share of plants that agree with consensus
    """
    # This function needs sap loader functions
    import sys
    sys.path.append(str(base_dir))
    from harness.sap_loader import load_all, plant_codes

    ref = []
    for split, sdf in load_all().items():
        for _, r in sdf.iterrows():
            ref.append(
                {
                    "split": split,
                    "unit_id": r["Material ID"],
                    "accepted": [hs6(c) for c in r["label_top3"] if hs6(c)],
                    "consensus": hs6(r.get("most_common_hs6")),
                    # plants that have a code
                    "plant_codes": {c: hs6(r.get(f"hs6_{c}")) for c in plant_codes if hs6(r.get(f"hs6_{c}"))},
                    "agreement": r.get("agreement"),
                }
            )

    # the silver files contain exact duplicate rows, so I keep one reference row per material,
    # otherwise the join would duplicate the evaluated rows (504 decisions -> 719 rows)
    ref = pd.DataFrame(ref).drop_duplicates(["split", "unit_id"])
    # here i do a left join, where every evaluated row keeps its place, even if a material is missing in the reference
    return df.merge(ref, on=["split", "unit_id"], how="left")

def load_steps(run_id:str) -> pd.DataFrame:
    """
    This function reads the logged steps of one run so that the error analysis sees how a decision came about 
    """
    # the run folder can be inside a subfolder of runs/
    matches = list(runs_dir.rglob(f"{run_id}/steps.jsonl"))
    path = matches[0] if matches else runs_dir / run_id / "steps.jsonl"
    # baseline runs have no steps file: then an empty table is returned
    return pd.read_json(path, lines=True) if path.exists() else pd.DataFrame()