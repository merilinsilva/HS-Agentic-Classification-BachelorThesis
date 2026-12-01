"""
This script runs the full-context comparison: the complete HS 2022 nomenclature, with notes is in the sys prompt.
Thus the model decides in one call without any retrieval tools.
To see if the model even needs tools to find the code, or if a long context is sufficient.
"""

#####IMPORTS
import argparse
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from harness.sap_loader import load_all
from harness.serialize import serialize
from llm.client import complete
from llm.decision import submit_decision, parse_decision
from llm.prompts import fill_placeholders, prompt_hash, load_gri
from llm.run_logger import RunLogger
from runners.pipeline import add_usage_logs, check_validity
#############

full_text = root_dir / "data/gir/GIR.md"
force_submit = {"type": "function", "function": {"name": "submit_decision"}}

def run_unit(row, condition:str, model:str, system: str, log):
    """
    This function does one call per material with the nomenclature and the material
    """
    unit_id = row["Material ID"]
    # I initialize cost tracking
    totals = {"prompt_tokens": 0, "completion_tokens":0, "reasoning_tokens": 0, "cost_usd": None, "latency_s": 0.0, "n_llm_calls": 0, "cached_tokens": 0}

    # The system message is first so that it can serve as cache
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": fill_placeholders("user_material", material=serialize(row, condition))}]
    # llm call with message
    resp = complete(messages, tools=[submit_decision], tool_choice=force_submit, model=model)
    # save used tokens
    add_usage_logs(totals, resp)
    totals["cached_tokens"] += resp.cached_tokens
    log.step(unit_id, 1, "llm_call", {"purpose": "decision", **resp.to_log()})

    if not resp.tool_calls:
        log.decision(unit_id, None, label=row["label"], n_steps=1, totals=totals, error="no submit_decision")
        return None

    decision, error = parse_decision(resp.tool_calls[0].arguments)

    if decision is None:
        log.decision(unit_id, None, label=row["label"], n_steps=1, totals=totals, error=error)
        return None

    totals["invalid_codes"] = check_validity(decision)
    log.decision(unit_id, decision, label=row["label"], n_steps=1, totals=totals)
    return decision

def run(split: str, condition: str, model:str, n:int | None = None, workers=1):
    """
    Runs everything on a whole split/set.
    """
    df = load_all()
    df = df[split]
    if n:
        df = df.head(n)

    # nomenclature into system prompt and hash covers it too now
    system = fill_placeholders("system_fullcontext", gri=load_gri(), nomenclature=full_text.read_text(encoding="utf-8"))
    p_hash = prompt_hash(system, [submit_decision])


    # Here i load the nomenclature for the first time
    from tools.nomenclature import load_index, build_lookup, load_notes
    load_index(); build_lookup(); load_notes()
    with RunLogger(mode="fullcontext", model=model, condition=condition, split=split, prompt_hash=p_hash, units_n=len(df), system_chars=len(system)) as log:
        def one(row):
            """
            One material: errors are logged and returned so the run continues
            """
            try:
                return row, run_unit(row, condition, model, system, log), None
            except Exception as e:
                log.step(row["Material ID"], 0, "error", {"message": repr(e)})
                log.decision(row["Material ID"], None, label=row["label"], n_steps=0, totals={}, error=repr(e))
                return row, None, e
                
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(one, row) for _, row in df.iterrows()]
            for i, f in enumerate(as_completed(futures), 1):
                row, d, e = f.result()
                result = f"ERROR {e}" if e else (d.top1 if d else "no decision")
                print(f"[{i}/{len(df)}] {row["Material ID"]}: {result} (label {row['label']})", flush=True)

        print("run saved as", log.run_id)

if __name__ == "__main__":
    # e.g. python3 -m runners.fullcontext --split dev --condition B --model gpt --n 2
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["dev", "test", "gold"])
    p.add_argument("--condition", default="B", choices=["A", "B", "C"])
    p.add_argument("--model", default="gpt")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--workers", type=int, default=1, help="materials processed in parallel")
    a = p.parse_args()

    run(a.split, a.condition, a.model, n=a.n, workers=a.workers)