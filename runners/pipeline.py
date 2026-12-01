"""
This script defines the fixed pipeline run, which runs through four defined steps for each material:
1. Serializing, where a material is transformed into one of the conditions A, B or C
2. LLM call to reformulate the search query in tariff language
3. Retrieving, where search_nomenclature is run once on the material text and top k subheadings are attached
4. LLM call that decised and answers via submit_decision
5. validity_check: checks if codes exist etc.

The pipeline bases it's knowledge on the same source as the agent (the nomenclature search),
what differes is that it doesn't control its steps, compared to the agent.
"""

#######IMPORTS
import argparse
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
# So that my scripts and functions are found
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from harness.sap_loader import load_all, subsample
from harness.serialize import serialize
from harness.masking import mask
from tools.nomenclature import search_nomenclature, get_code
from llm.client import complete
from llm.decision import submit_decision, parse_decision
from llm.prompts import system_prompt, fill_placeholders, load, prompt_hash
from llm.run_logger import RunLogger
##############

# Here I define that submit_decision for when a budget runs out
force_submit = {"type": "function", "function": {"name": "submit_decision"}}


def add_usage_logs(totals: dict, r) -> None:
    """
    This function adds tokens, cost, and latency of one LLM call to the totals of that material.
    """
    totals["prompt_tokens"] += r.prompt_tokens
    totals["completion_tokens"] += r.completion_tokens
    totals["reasoning_tokens"] += r.reasoning_tokens
    totals["latency_s"] += r.latency_s
    totals["n_llm_calls"] += 1
    if r.cost_usd is not None:
        totals["cost_usd"] = (totals["cost_usd"] or 0) + r.cost_usd


def rewrite_query(material_text:str, model:str, totals:dict, log, unit_id:str) -> str:
    """
    This function creates the LLM call that reformulates the serialized material into a short in tariff language query.
    If the call returns nonsense, the original material text is used
    """
    # LLM call
    resp = complete([{"role":"user", "content": fill_placeholders("rewrite_query", material=material_text)}],
                    model=model
                    )

    # Store cost etc.
    add_usage_logs(totals, resp)
    # Log the step
    log.step(unit_id, 1, "llm_call", {"purpose": "rewrite", **resp.to_log()})

    query = (resp.content or "").strip().strip('"').splitlines()[0] if resp.content else ""
    # I serialize (mask) the query
    return mask(query) if query else material_text

def format_candidates(search_json: str) -> str:
    """
    This function  turns the json result from search_nomenclature into
    a readable list for the llm prompt
    """
    results = json.loads(search_json).get("results", [])
    lines = []

    for i, code in enumerate(results, 1):
        lines.append(f"{i}. {code['code']} | Chapter {code['chapter']} | Heading {code['heading']}\n | Subheading {code['subheading']}")

    return "\n".join(lines) if lines else "no candidate codes found"

def check_validity(decision) -> list[str]:
    """
    This function returns the proposed code that dont exist in HS 2022
    If it is empty, all codes are valid
    """
    return [c.code for c in decision.top3 if not json.loads(get_code(c.code)).get("exists")]

def run_unit(row, condition:str, model:str, system: str, log, k: int = 8, rewrite: bool = True):
    """
    This function runs the actual pipeline for one material and logs the steps using run_logger.py
    """

    unit_id = row["Material ID"]
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": None, "latency_s": 0.0, "n_llm_calls": 0}

    # Here I serialize the the material text
    material = serialize(row, condition)

    # Next i reformulate the search query
    if rewrite:
        query = rewrite_query(material, model, totals, log, unit_id)
    else:
        query = material
    
    # Here the code search happens
    search_json = search_nomenclature(query, k=k)
    log.step(unit_id, 2, "tool_call", {"name": "search_nomenclature", "arguments": {"query": query, "k": k}, "result": search_json})

    # Here, the second call happens, where the final decision happens
    user = (fill_placeholders("user_material", material=material) + "\n\n" + fill_placeholders("user_candidates", candidates=format_candidates(search_json)))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    resp = complete(messages, tools=[submit_decision], tool_choice=force_submit, model=model)
    add_usage_logs(totals, resp)
    log.step(unit_id, 3, "llm_call", {"purpose": "decision", **resp.to_log()})
    # This means the model did not return any decision, so I need to log it as missing and stop the run
    if not resp.tool_calls:
        log.decision(unit_id, None, label=row["label"], n_steps=3, totals=totals, error="model did not call submit_decision")
        return None

    decision, error = parse_decision(resp.tool_calls[0].arguments)

    # Next is one repair attempt if the answer was formally invalid
    if decision is None:
        log.step(unit_id, 3, "invalid_decision", {"message": error})
        messages += [resp.as_message(), {"role": "tool", "tool_call_id": resp.tool_calls[0].id, "content": error}]
        response = complete(messages, tools=[submit_decision], tool_choice=force_submit, model=model)
        add_usage_logs(totals, response)
        log.step(unit_id, 4, "llm_call", {"purpose": "repair", **response.to_log()})
        if response.tool_calls:
            decision, error = parse_decision(response.tool_calls[0].arguments)


    # If decision is still none we stop the run
    if decision is None:
        log.decision(unit_id, None, label=row["label"], n_steps=4, totals=totals, error=error)
        return None

    # The last step is a validity check for invalid codes. This gets flagged and not corrected, since the pipeline has no second chance
    invalid = check_validity(decision)
    log.step(unit_id, 5, "verification", {"passed": not invalid, "invalid_codes": invalid})

    totals["invalid_codes"] = invalid
    totals["query"] = query
    log.decision(unit_id, decision, label=row["label"], n_steps=5, totals=totals)
    return decision

def run(split:str, condition:str, model:str, n: int | None = None, sample: int | None = None, k: int = 8, rewrite: bool = True, workers=1):
    """
    This functoon runs the pipeline on a whole set, or the first n rows, if n is set.
    It then logs it as one run and one failing material does not stop that run, but it logs the error and goes on with the next material.
    """

    df = load_all()
    df = df[split]
    # Get n first row, if n set
    if n:
        df = df.head(n)
    # or a stratified random sample of the split
    if sample:
        df = subsample(df, sample)

    system = system_prompt("pipeline")
    # the hash should cover everything the LLM reads: system prompt, rewrite prompt and tool schema
    prom_hash = prompt_hash(system + "\n\n" + (load("rewrite_query") if rewrite else ""), [submit_decision])

    # Here i load the nomenclature for the first time
    from tools.nomenclature import load_index, build_lookup, load_notes
    load_index(); build_lookup(); load_notes()
    
    with RunLogger(mode="pipeline", model=model, condition=condition, split=split, prompt_hash=prom_hash, rewrite=rewrite, k=k, n_units=len(df), sample=sample) as log:
        def one(row):
            """
            One material: errors are logged and returned so the run continues
            """
            try:
                return row, run_unit(row, condition, model, system, log, k=k, rewrite=rewrite), None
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
        # Print to know when the run is done
        print("Run saved as", log.run_id)

# Here I define the command line arguments, so that i can run everything from the terminal with different settings
if __name__ == '__main__':
    # I can then run it as: python3 -m runners.pipeline --split dev --condition B --model gpt --n 10
    z = argparse.ArgumentParser()
    z.add_argument("--split", default="dev", choices=["dev", "test", "gold"])
    z.add_argument("--condition", default="A", choices=["A", "B", "C"])
    z.add_argument("--model", default="gpt") 
    z.add_argument("--n", type=int, default=None, help="Look at only first n materials in the data given") 
    z.add_argument("--sample", type=int, default=None, help="Stratified random sample of about n materials (seed 42)")
    z.add_argument("--k", type=int, default=8, help="Return k codes from search_nomenclature") 
    z.add_argument("--no-rewrite", action="store_true", help="Search with the raw material text")
    z.add_argument("--workers", type=int, default=1, help="materials processed in parallel") 

    arg = z.parse_args()
    run(arg.split, arg.condition, arg.model, n=arg.n, sample=arg.sample, k=arg.k, rewrite=not arg.no_rewrite, workers=arg.workers)