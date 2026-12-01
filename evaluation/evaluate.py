"""
This script runs the whole evaluation on logged runs of one set
and writes the results to results/<name>: csv tables, figures, and an excel for qualitative manual error coding

e.g.: python3 -m evaluation.evaluate --split gold, --name main_tests --compare "agent|gpt|b" "pipeline|gpt|B"
"""

#######IMPORTS
import argparse
import sys
# builds all pairs of systems for the significance tests
from itertools import combinations
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from harness.sap_loader import load_hs6
from evaluation.data import load_runs, attach_reference
from evaluation import metrics as M
from evaluation import errors as E
from evaluation import plots as P
##############

def main(split: str, name:str, compare: list[str] | None, qualitative:bool):
    out = root_dir / "results" / name
    out.mkdir(parents=True, exist_ok=True)

    # I load the data
    df = load_runs(split=split)
    # if nothing was logged for the split, report
    if df.empty:
        print(f"No runs found for split: {split}")
        return

    # with --compare, every table and figure only contains the compared systems
    if compare:
        unknown = [s for s in compare if s not in set(df["system"])]
        if unknown:
            print(f"WARNING: not found in the {split} runs and skipped: {unknown}\n available: {sorted(df['system'].unique())}")
        compare = [s for s in compare if s not in unknown]
        if not compare:
            print("None of the compared systems was found")
            return
        df = df[df["system"].isin(compare)]

    # i add expert-accepted codes, SAP consensus, plant codes
    df = attach_reference(df)
    # i add boolean columns at 2, 4, 6 digits, top3, invalid codes ...
    df = M.add_correctness(df, load_hs6())
    print(f"{df["run_id"].nunique()} runs, {df["system"].nunique()} systems, {df['unit_id'].nunique()} materials")

    tables = {}

    # Now I get the accuracy into the table 
    # per level, invalid codes, mean +- sd over runs, bootstrap CI
    tables["accuracy"] = M.accuracy_table(df)

    # here the significance tests
    systems = compare or sorted(df["system"].unique())
    # McNeymar for every pair and Holm correction
    tables["significance"] = M.compare_systems(df, list(combinations(systems, 2)))

    # here i get the calibration and deferral

    # ece, brier scor, raw and platt-scaled
    tables["calibration"] = M.calibration_table(df)
    # accuracy by number of steps the agent used
    tables["agent_steps"] = M.accuracy_by_step(df)

    # i take the disagreement with sap codes vs expert codes
    if split == "gold":
        tables["disagreement"] = M.disagreement_table(df)
        tables["plants_vs_expert"] = M.plant_vs_expert(df)

    # Here I get the reproduction by agreement
    if split in ("dev", "test"):
        tables["reproduction_by_agreement"] = M.reproduction_by_agreement(df)

    # here the error analysis
    tools = E.tool_use(df)
    # share of each error category per system
    tables["errors"] = E.error_table(df, tools)
    if not tools.empty:
        # recall@k of the first search
        tables["retrieval_recall"] = E.retrieval_recall(tools, df)
        tools.to_csv( out / "tool_use_per_material.csv")

    # I save and display all tables
    for t_name, t in tables.items():
        if t is not None and len(t):
            t.to_csv(out / f"{t_name}.csv")
            print(f" {t_name} - {t.to_string()}")


    # Here the figures ate computed
    P.reliability_diagram(df, out / "reliability.png", systems=compare)
    P.risk_coverage_plot(df, out / "risk_coverage.png", systems=compare)

    # Now i compute the sheet for qualitative coding
    # There is the optional parameter called --no-qualitative, if not given, it's true
    if qualitative:
        # done for llm systems (not knn)
        llm = df[df["mode"].isin(["agent", "pipeline"])]
        # only done when there are LLM runs
        if len(llm):
            E.qualitative_sheet(llm, tools, out / "qualitative_errors.xlsx")
    # save the table
    df.to_pickle(out / "per_material.pkl")
    # print location
    print(f"Results save in {out}")


# Finally, I create the argument parser to be able to run with different settings
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="gold", choices=["dev", "test", "gold"])
    p.add_argument("--name", default=None, help="results folder name")
    # if not specified, all systems are compared
    p.add_argument("--compare", nargs="*", default=None)
    p.add_argument("--no-qualitative", action="store_true", help="skip excel sheet")
    a = p.parse_args()

    main(a.split, a.name or a.split, a.compare, qualitative= not a.no_qualitative)





