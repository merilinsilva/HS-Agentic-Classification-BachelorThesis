"""
This script creates three files to write the logs for each run as JSONL:
runs/<run_id>/config.json - run-configuration, excuted once
runs/<run_id>/steps.jsonl - one line per step
runs/<run_id>/decisions.jsonl = one line per material with the final decision

Every line carries run_id, unit_id, condition, model, prompt hash and index version.

- runs/ is in gitignore for privacy reasons and only analyzed in the bachelor's thesis by looking at some examples and doing quantitive data analysis
"""

#####IMPORTS
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import threading
############

# Here I define the paths
base_dir = Path(__file__).resolve().parent.parent
runs = base_dir / "runs"
index_meta = base_dir / "data/nomenclature_2022/nomenclature_index_meta.json"

def _now() -> str:
    """
    For logging the runs, the current time is returned here in ISO format, UTC
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def index_version() -> str | None:
    """
    This function reads the build time of the nomenclature index, so the index version used is logged.
    """
    try: 
        return json.loads(index_meta.read_text(encoding="utf-8"))["built_at"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None

class RunLogger:
    """
    This class defines the logger, and one class instance should be created per run

    log = RunLogger(mode="agent", model="gpt", condition="B", split="dev", prompt_hash=h,...)
    log.step(unit_id, step=1, kind="llm_call", data=response.to_log())
    log.decision(unit_id, decision=d, label=..., n_steps=..., totals=...)

    """
    def __init__(self, mode:str, model:str, condition:str, split: str, prompt_hash: str, **config):
        # Here I create the run id, which is the time of the run, plus the setup
        t = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{t}_{mode}_{model}_{condition}"

        # Create a folder for each run_id
        self.dir = runs / self.run_id
        # Doesnt overwrite existing runs
        self.dir.mkdir(parents=True, exist_ok=False)

        # Fields repeated in every line to analyze later
        self.base = {
            "run_id": self.run_id,
            "mode": mode,
            "model": model,
            "condition": condition,
            "split": split,
            "prompt_hash": prompt_hash,
            "index_built_at": index_version()
        } 

        # Run config is written once
        self.config = {**self.base, "started_at": _now(), **config}
        (self.dir / "config.json").write_text(json.dumps(self.config, indent=2, default=str), encoding="utf-8")

        self._steps = open(self.dir / "steps.jsonl", "a", encoding="utf-8")
        self._decisions = open(self.dir / "decisions.jsonl", "a", encoding="utf-8")
        self._lock = threading.Lock()

    # Claude recommendation
    def _write(self, f, record:dict):
        """
        This function writes one log as one line and flushes directly after, so a crash doesnt lose lines that wered logged.
        """
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        # Makes it so with different threads that are writing at the same time, lines aren't mixed up in the jsonls
        with self._lock:
            f.write(line)
            f.flush()

    def step(self, unit_id: str, step: int, kind: str, data: dict):
        """
        This function logs one step of one material such as lmm_call or tool_call
        """
        self._write(self._steps, {**self.base, "unit_id": unit_id, "step": step, "kind": kind, "time": _now(), **data})

    def decision(self, unit_id: str, decision, label:str | None, n_steps: int, totals: dict, forced: bool = False, error: str | None = None):
        """
        This function logs the final decision of a material classification (one per line)
        - decision: code decision
        - label: evaluated target
        - totals: summed tokens, cost, latency over steps of that entry
        - forced: True if the decision was forced, because of budget lack
        """
        record = {
            **self.base,
            "unit_id": unit_id,
            "time": _now(),
            "label": label,
            "n_steps": n_steps,
            "forced": forced,
            "error": error,
            "decision": decision.model_dump() if decision is not None else None,
            "top1": decision.top1 if decision is not None else None,
            "top1_conf": decision.top1_conf if decision is not None else None,
            **totals
        }
        self._write(self._decisions, record)

    def prediction(self, unit_id:str, top3: list[tuple[str, float]], label:str | None, **extra):
        """
        This function logs the baseline prediction (codes, confidences, no Decision) in the same columns as decision()
        so that pipeline, agent, and baselines are evaluated by the same code.
        """
        record = {**self.base, "unit_id": unit_id, "time":_now(), "label":label, "decision": {"top3": [{"code": c, "confidence": p} for c, p in top3]},
                  "top1": top3[0][0] if top3 else None, "top1_conf": top3[0][1] if top3 else None, **extra}
        self._write(self._decisions, record)

    def close(self):
        """
        This function closes the files/records when a run finishes
        """
        self._steps.close()
        self._decisions.close()
        # Need to document finishing time
        self.config["finished_at"] = _now()
        (self.dir / "config.json").write_text(json.dumps(self.config, indent=2, default=str), encoding="utf-8")

    # I implement two dunder methods to allow the code to do with RunLogger() as log so that the file closes even if the run crashes
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.close()

def load_run(run_id: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    This function reads a finished run and returns config, steps table, decisions table
    """
    dir = runs / run_id
    config = json.loads((dir / "config.json").read_text(encoding="utf-8"))
    steps = pd.read_json(dir / "steps.jsonl", lines=True)
    decisions = pd.read_json(dir / "decisions.jsonl", lines=True)
    return config, steps, decisions


if __name__=="__main__":
    # I let Claude create a run with one material that i chose and two steps and one decision
    import sys
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.append(str(root_dir))
    from llm.decision import parse_decision

    d, _ = parse_decision({
        "top3": [{"code": "480593", "confidence": 0.8}],
        "gri_applied": ["GRI 1", "GRI 6"], "defer": False,
        "justification": "Uncalendered paperboard of 500 g/m2, heading 48.05, subheading by weight.",
    })

    with RunLogger(mode="agent", model="gpt", condition="B", split="dev",
                   prompt_hash="test123", workflow=False, web=False, max_steps=8) as log:
        log.step("E3EK410.1000R0120", 1, "llm_call", {"prompt_tokens": 900, "completion_tokens": 50,
                                                      "cost_usd": 0.002, "latency_s": 1.4})
        log.step("E3EK410.1000R0120", 1, "tool_call", {"name": "get_code", "arguments": {"code": "480593"},
                                                       "result": '{"exists": true}'})
        log.decision("E3EK410.1000R0120", d, label="480640", n_steps=2,
                     totals={"prompt_tokens": 900, "completion_tokens": 50, "cost_usd": 0.002, "latency_s": 1.4})
        run_id = log.run_id

    config, steps, decisions = load_run(run_id)
    print(config)
    print(steps[["unit_id", "step", "kind", "name"]])
    print(decisions[["unit_id", "top1", "top1_conf", "label", "n_steps", "cost_usd"]])