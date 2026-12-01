"""
This script loads the required prompt in prompts/ and fills their placeholders. 
It also computes one hash over all prompts and tool schemas, so that the exact version can be logged.
"""

####IMPORTS
import hashlib
import json
from pathlib import Path
###########
# I set where the prompts can be found
prompt_dir = Path(__file__).resolve().parent / "prompts"
root_dir = Path(__file__).resolve().parent.parent
gri_path = root_dir / "data/gir/GIR.md"

def load_gri() -> str:
    """
    This function loads the full text of the GRI. It is in every
    classification prompt so that the same legal rules apply to each setup
    """
    return gri_path.read_text(encoding="utf-8").strip()

def load(name: str) -> str:
    """
    This function reads a prompt file and returns it.
    """
    path = (prompt_dir / f"{name}.md")

    return path.read_text(encoding="utf-8").strip()

def fill_placeholders(name:str, **values) -> str:
    """
    This function reads the prompt file and takes the unpacked values to fill placeholders {} with them.
    """
    text = load(name)

    for k, v in values.items():
        text = text.replace("{" + k + "}", str(v))

    return text

def system_prompt(mode:str, max_steps: int=8, workflow: bool = False, web: bool = False, tips: bool = False) -> str:
    """
    This function combines the general system prompt with the mode specific one, e.g., pipeline or agent etc.
    For the agent version it also fills {max_steps}.
    """
    if mode not in ("pipeline", "agent"):
        raise ValueError("Mode must be pipeline or agent")
    if mode == "pipeline" and (workflow or web):
        raise ValueError("web access and worflow is only available for agent mode")

    blocks = [load("system_core"), load_gri(), fill_placeholders(f"system_{mode}", max_steps=max_steps)]
    if workflow:
        blocks.append(load("block_workflow"))
    if web:
        blocks.append(load("block_web"))
    if tips:
        blocks.append(load("block_tips"))


    return "\n\n".join(blocks)

def prompt_hash(system_text: str, tool_schemas: list[dict]) -> str:
    """
    This function creates a hash over the system prompt and tool schemas, so that the exact version is logged
    """
    h = hashlib.sha256()
    h.update(system_text.encode())
    h.update(json.dumps(tool_schemas, sort_keys=True).encode())
    return h.hexdigest()[:12]

# Here I do some quick tests, done with claude
if __name__ == "__main__":
    import re
    import sys
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.append(str(root_dir))
    from tools.schema import get_tools

    # 1. All valid combinations: (mode, workflow, web)
    combos = [("pipeline", False, False),
              ("agent", False, False), ("agent", True, False),
              ("agent", False, True), ("agent", True, True)]

    workflow_text = load("block_workflow")
    web_text = load("block_web")
    hashes = {}

    for mode, workflow, web in combos:
        text = system_prompt(mode, max_steps=8, workflow=workflow, web=web)
        # The pipeline gets only submit_decision; the agent gets its tools (+ web if enabled)
        tools = get_tools(web=web)[0] if mode == "agent" else [get_tools()[0][-1]]
        h = prompt_hash(text, tools)
        hashes[(mode, workflow, web)] = h

        # 2. No placeholder left unfilled
        leftover = re.findall(r"\{[a-z_]+\}", text)
        # 3. Blocks included exactly when they should be
        ok_workflow = (workflow_text in text) == workflow
        ok_web = (web_text in text) == web
        print(f"{mode:8} workflow={workflow!s:5} web={web!s:5} hash={h} "
              f"chars={len(text):5} leftover={leftover or 'none'} "
              f"workflow_ok={ok_workflow} web_ok={ok_web}")

    # 4. Same input -> same hash; every combination -> its own hash
    again = prompt_hash(system_prompt("agent"), get_tools()[0])
    print("hash stable:", again == hashes[("agent", False, False)])
    print("all hashes different:", len(set(hashes.values())) == len(hashes))

    # 5. Invalid combination must be rejected
    try:
        system_prompt("pipeline", web=True)
        print("pipeline + web: NOT rejected (bug)")
    except ValueError:
        print("pipeline + web: rejected (ok)")

    # The filled user message, to read by eye
    print(fill_placeholders("user_material", material="Description (EN): PAPER EK410-1100 76X280X1100 mm"))