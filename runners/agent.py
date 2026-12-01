"""
This script defines the agent loop, where compared to the pipeline the LLM itself decides its steps, such as what tools to call
how to handle a result and when to stop with submit_decision.

However, to still retain some control, I implement two checks:
1. I define max_steps, which is a maximum of LLM calls allowed before being forced to call submit_decision
2. Based on the CRITIC paper by Zhibin Gou et al. before the LLM just makes a decision, it checks if the code exists in the HS '22 nomenclature and the agent needs to read the chapter notes of the first code
    a) If a check fails, the feedback goes back to the LLM and it can decide if it wants to change the code

It uses helper functions from runners.pipeline
"""

######IMPORTS
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from harness.sap_loader import load_all, subsample
from harness.serialize import serialize
from tools.schema import get_tools
from llm.client import complete
from llm.decision import parse_decision
from llm.prompts import system_prompt, fill_placeholders, load, prompt_hash
from llm.run_logger import RunLogger
from runners.pipeline import add_usage_logs, check_validity
from tools.precedents import PrecedentIndex
from runners.knn import reference_set
##############

# I define the schema for the function that is called to terminate the loop
force_submit = {"type": "function", "function": {"name": "submit_decision"}}

def verify_critic(decision, chapters_read:set[str]) -> list[str]:
    """
    This function does a check on the LLM's decision against code validity and chapter notes.
    If it returns an empty list, then all tests passed.
    """
    problems = []

    # Here, I check if the code exists in HS '22
    for code in check_validity(decision):
        problems.append(f"Code {code} does not exist in the HS nomenclature 2022, use get_code or get_subheading")

    # Next chapter notes are should be read
    chapter = decision.top1[:2]
    if chapter not in chapters_read:
        problems.append(f"You have missed the chapter notes of chapter {chapter}, use get_notes so you know that the product is not excluded")

    return problems

def call_tool(call, functions:dict) -> str:
    """
    This function makes one tool call and returns a string for the LLM, if it crashed/fails a feedback is still provided so that the model can react
    """
    # Function error
    if call.parse_error:
        return json.dumps({"error": call.parse_error})
    # Unknown function
    if call.name not in functions:
        return json.dumps({"error": f"Unknown tool call {call.name}"})
    # Here tool excecution is handled
    try:
        return functions[call.name](**call.arguments)
    except TypeError as e:
        return json.dumps({"error": f"Invalid arguments for {call.name}: {e}"})
    except Exception as e:
        return json.dumps({"error": f"{call.name} failed: {e}"})

def run_unit(row, condition:str, model: str, system: str, tools:list, functions:dict, log, max_steps: int = 20, max_verification: int = 2, index=None):
    """
    Like in the pipeline code, this function runs the agent loop for a single product entry and logs the steps.
    It returns a Decision or None, if nothing was reached.
    """
    unit_id = row["Material ID"]
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": None, "latency_s": 0.0, "n_llm_calls": 0}
    # I count for my analysis how many times each tool was called
    tool_counts = Counter()
    # What chapter notes were used
    chapters_read = set()
    # and how many times the decision was sent back
    n_verifications = 0

    # bind the knn tool to this material, so it excludes the material's own group
    if index is not None:
        functions = {**functions, "similar_materials": lambda k=5: index.tool_result(row, k)}

    messages = [{"role": "system", "content": system}, {"role": "user", "content": fill_placeholders("user_material", material=serialize(row, condition))}]

    def finish(decision, step, forced=False, problems=None, error=None):
        """
        This nested function logs the final result of the material (each one line in jsonl)
        + returns it
        """
        totals.update(tool_counts=dict(tool_counts), n_verifications=n_verifications, unresolved_problems=problems or [], invalid_codes=check_validity(decision) if decision else [])
        log.decision(unit_id, decision, label=row["label"], n_steps=step, totals=totals, forced=forced, error=error)

        return decision

    # Here the agent loop starts and the LLM decides each step
    for step in range(1, max_steps + 1):
        # LLM call
        r = complete(messages, tools=tools, model=model)
        # Save tokens etc
        add_usage_logs(totals, r)
        # log step
        log.step(unit_id, step, "llm_call", r.to_log())
        # I append the llm response to the original message for context retention
        messages.append(r.as_message())

        # If the model didnt request a tool, it should call submit_decision
        if not r.tool_calls:
            messages.append({"role":"user", "content":"Use the tools, the call submit_decision."})
            continue

        # If tools are requested, one goes through each individually and calls it and logs it
        for call in r.tool_calls:
            tool_counts[call.name] += 1

            if call.name == "submit_decision":
                decision, error = parse_decision(call.arguments)
                if decision is None:
                    # e.g. a format error
                    result = error
                    log.step(unit_id, step, "invalid_decision", {"messages": error})
                else:
                    # CRITIC check
                    problems = verify_critic(decision, chapters_read)
                    log.step(unit_id, step, "verification", {"passed": not problems, "problems": problems})
                    # If verification passes:
                    if not problems:
                        return finish(decision, step)
                    if n_verifications >= max_verification:
                        return finish(decision, step, problems=problems)
                    n_verifications += 1
                    result = fill_placeholders("verification_failed", problems="\n".join(f"[{p}]" for p in problems))
            # If it is any other tool call
            else:
                result = call_tool(call, functions)
                # Here I saved read chapter notes
                if call.name == "get_notes" and call.arguments.get("chapter"):
                    chapters_read.add("".join(c for c in str(call.arguments["chapter"]) if c.isdigit()).zfill(2)[:2])
                log.step(unit_id, step, "tool_call", {"name": call.name, "arguments": call.arguments, "result": result})
            # We add the called tool and results into the context
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # If the budget is reached, a final answer is also forced
    messages.append({"role": "user", "content": load("force_final")})
    r = complete(messages, tools=tools, tool_choice=force_submit, model=model)
    add_usage_logs(totals, r)
    log.step(unit_id, max_steps + 1, "llm_call", {"purpose": "forced_final", **r.to_log()})

    if not r.tool_calls:
        return finish(None, max_steps + 1, forced=True, error="no decision after forced finish, due to budget maximum reached")
    decision, error = parse_decision(r.tool_calls[0].arguments)
    if decision is None:
        return finish(None, max_steps + 1, forced=True, error=error)
    # Final round, open problems are returned for analysis
    return finish(decision, max_steps + 1, forced=True, problems=verify_critic(decision, chapters_read))

def run(split: str, condition:str, model:str, n:int | None = None, sample: int | None = None, max_steps: int = 20, workflow:bool = False, web: bool = False, knn: bool = False, workers: int=1, tips: bool = False):
    """
    This function runs the same loop as run_unit, but for a set and logs as one run
    """
    sets = load_all()
    df = sets[split]

    # Look at first n materials
    if n:
        df = df.head(n)
    # or a stratified random sample of the split
    if sample:
        df = subsample(df, sample)

    # I build the index once per run if knn is on
    index = None
    if knn:
        index = PrecedentIndex(reference_set(sets), condition)

    tools, functions = get_tools(web=web, knn=knn)
    system = system_prompt("agent", max_steps=max_steps, workflow=workflow, web=web, tips=tips)
    # The hash defines what the LLM can read in prompts/
    p_hash = prompt_hash(system + load("force_final") + load("verification_failed"), tools)

    # Here i load the nomenclature for the first time
    from tools.nomenclature import load_index, build_lookup, load_notes
    load_index(); build_lookup(); load_notes()

    # I log everything in three files per run
    with RunLogger(mode="agent", model=model, condition=condition, split=split, prompt_hash=p_hash, max_steps=max_steps, workflow=workflow, web=web, knn=knn, n_units=len(df), tips=tips, sample=sample) as log:
        def one(row):
            """
            One material: errors are logged and returned so the run continues
            """
            try:
                return row, run_unit(row, condition, model, system, tools, functions, log, max_steps=max_steps, index=index), None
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
        print("Run saved as ", log.run_id)

# Here the arguments for the parser are defined
if __name__ == '__main__':
    # python3 -m runners.agent_loop --split dev, --condition B --model gpt --n 10
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["dev", "test", "gold"])
    p.add_argument("--condition", default="A", choices=["A", "B", "C"])
    p.add_argument("--model", default="gpt")
    p.add_argument("--n", type=int, default=None, help="Look at the first n materials")
    p.add_argument("--sample", type=int, default=None, help="Stratified random sample of about n materials (seed 42)")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--workflow", action="store_true", help="Add in the prompt a recommended workflow for the agent")
    p.add_argument("--web", action="store_true", help="Give the agent the web_search tool")
    p.add_argument("--knn", action="store_true", help="Give the agent the similar_materials tool")
    p.add_argument("--workers", type=int, default=1, help="materials processed in parallel")
    p.add_argument("--tips", action="store_true", help="Add classification tips to system prompt")
    a = p.parse_args()
    run(a.split, a.condition, a.model, n=a.n, sample=a.sample, max_steps=a.max_steps, workflow=a.workflow, web=a.web, knn=a.knn, workers=a.workers, tips=a.tips)