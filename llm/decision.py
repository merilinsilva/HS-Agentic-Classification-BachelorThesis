"""
This script defines what every LLM variation must return, meaning pipeline vs. agent and every model.
    - it defines the structure with Pydantic
    - it generates the tool schema for submit_decision so that schema and validation stay harmonious
    - it also validates the models answer and if it is invalid, a error message is returned, so that the agent can correct itself.
"""

#####IMPORTS
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
# I had to look into this module, since it was quite unknown to me: https://pydantic.dev/
#   BaseModel: foundational class to inherit from to define data structure. It automatically parses, validates and serializes your data
#   ConfigDict: this is a dictionary-based configuration object that is used to customize model behaviors, such as making objects immutable
#   Field: utility function that is used to provide extra metadata, validation constraints and default values for individual model attributes
#   ValidationError: is an exception raised by Pyndantic when input data fails to pass the validation rules -> used for the agent too
#   field_validator: is a decorator that helps writing custom validators or tranformation logic for a field in the model
#   model_validator: also a decorator is used to validate/modify a model instance at once, which I use since the validation depends on multiple fields interacting together 
############

# Here I define the GIR, since I want the model to cite them
gri = Literal["GRI 1", "GRI 2(a)", "GRI 2(b)", "GRI 3(a)", "GRI 3(b)", "GRI 3(c)", "GRI 4", "GRI 5(a)", "GRI 5(b)", "GRI 6"]

def continuous_hs6(code:str) -> str:
    """
    This function normalizes codes to a continuous version without dots/spaces.
    It also handles missing leading zeros
    """
    new_code = re.sub(r"\D", "", str(code))
    if len(new_code) % 2 == 1:
        new_code = "0" + new_code                              # lost leading zero (chapters 01-09)
    if len(new_code) < 6:
        raise ValueError(f"'{code}' is not a 6-digit HS code (a 4-digit heading is not enough)")
    return new_code[:6] if len(new_code) >= 6 else new_code

class Candidate(BaseModel):
    """
    This class takes one proposed HS6 code with the model's confidence of correctness.
    """
    # Unknown fields should be rejected
    model_config = ConfigDict(extra="forbid")

    code: str = Field(description="HS 2022 subheading, 6 digits, e.g. '854790'")
    confidence: float = Field(ge=0, le=1, description="Probability of 0 to 1 that the code is correct from the model's view")

    @field_validator("code")
    @classmethod
    def _normalize_code(cls, v: str) -> str:
        return continuous_hs6(v)


class NoteCitation(BaseModel):
    """
    Stores the legal note that the model bases its decision on.
    """
    model_config = ConfigDict(extra="forbid")

    scope: Literal["chapter", "section"]
    ref: str = Field(description="Chapter number or section number")
    note_type: Literal["Note", "Subheading Note"] = "Note"
    number: int = Field(ge=1, description="Note number")
    how_applied: str = Field(max_length=300, description="One sentence that describes what the note says about the product, don't uses dots in codes")


class Decision(BaseModel):
    """
    This class defines the decision from a model for one material.
    """
    model_config = ConfigDict(extra="forbid")

    top3: list[Candidate] = Field(
        min_length=1, max_length=3,
        description="1 to 3 candidate codes, where the most likely is first. If you are certain about one, only return that one. Confidence should sum up to 1 at max."
    )
    gri_applied: list[gri] = Field(min_length=1, description="The GRI used to decide on the first candidate, e.g., ['GRI 1', 'GRI 2(b)']")
    notes_cited: list[NoteCitation] = Field(default_factory=list, description="Section/chapter notes the decision relies on, empty if none")
    characteristics_used: list[str] = Field(default_factory=list, description="Which attributes helped on the decision. Example: ['BOM level 1', 'Product Hierarchy']")
    defer: bool = Field(description="True if information is not enough for a reliable decision and should be human reviewed")
    defer_reason: str | None = Field(default=None, max_length=300, description="Required if defered to describe what was unclear or missing")
    justification: str = Field(min_length=20, max_length=2000, description="Short reasoning for first candidate, such as what the product is, which heading and why, which subheading and why (GRI 6), why not other codes. Don't use dots in the codes")

    @model_validator(mode="after")
    def _check_consistency(self):
        """
        This function checks that the fields are consistent
        """
        codes = [c.code for c in self.top3]

        # The codes should be unique
        if len(set(codes)) != len(codes):
            raise ValueError("top3 contains the same code more than once")

        # The most likely code should come first
        confindences = [c.confidence for c in self.top3]
        if confindences != sorted(confindences, reverse=True):
            raise ValueError("Codes need to be sorted descending by confidence")

        # Confidence scores should sum up to max 1 with .01 tolerance
        if sum(confindences) > 1.01:
            raise ValueError(f"confidences sum to {sum(confindences)}, which exceeds the limit of 1.00")
        # Deferred materials need a reason
        if self.defer and not self.defer_reason:
            raise ValueError("a deferal needs a defer_reason")

        return self

    # This is a decorator in pythomn that turns a class method into a "getter" attribute, which allows to access the computed return value - docs.pydantic.dev
    @property
    def top1(self) -> str:
        """
        This function extracts the most likely code
        """
        return self.top3[0].code

    @property
    def top1_conf(self) -> float:
        return self.top3[0].confidence

######### Here I define the lool schema for the agent to submit its decision and to parse the answer

def _inline_refs(schema: dict) -> dict:
    """
    I learned that Pydantic puts nested models into "$defs" and links them with "$ref".
    Now every model handles $ref well in tool schemas, so this function replaces them  with 
    referenced definition and removes "$defs".
    """
    # I take the def section of the schema that holds the nested models
    defs = schema.pop("$defs", {})

    def resolve(node):
        """
        Walks through the schema recursively (node by node) and replaces references with their definitions
        """
        # Here is if the node is a dictionary/json obj
        if isinstance(node, dict):
            if "$ref" in node:
                # Take name after last /, which is the candidate
                name = node["$ref"].split("/")[-1]
                # and replace the ref with a copy of that def, and the def may contain ref, so recursion
                return resolve(dict(defs[name]))
            # If it isnt a ref, i keep the dict and resolve vals inside it
            return {k: resolve(v) for k, v in node.items()}

        # If the node is a list
        if isinstance(node, list):
            return [resolve(v) for v in node]

        # Plain value
        return node
    # Now I start at the top, which the schema and go through the nodes
    return resolve(schema)

def decision_json_schema() -> dict:
    """
    this defines the JSON schema of Decision with references inlined and titles removed
    """
    schema = _inline_refs(Decision.model_json_schema())

    def drop_titles(node):
        if isinstance(node, dict):
            return {k: drop_titles(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [drop_titles(v) for v in node]
        return node

    return drop_titles(schema)


# Here I define the schema for the submit_decision tool
# It's the constant after the decision_json_schema() fucntion.
# It's not a Python function. The other tools do work and return a result, submiy_decision does nothing, but end the loop.
# The agent should recognize it by name and run parse_decision
submit_decision = {
    "type": "function",
    "function": {
        "name": "submit_decision",
        "description": "Submit final classification. Should be called once when you are done and verify every cdoe with get_code before submitting. If teh information is really not sufficient for a decision, set defer=true and explain why",
        "parameters": decision_json_schema(),
    },
}

def parse_decision(data: dict | str) -> tuple[Decision | None, str | None]:
    """
    This function validates the model's outputs, such as tool arguments or a JSON scring from the pipeline.
    It returns a (Decision, None) if valid, or (None, error message). Message is written so it can be sent back to the agent to correct its answer.
    """
    try:
        if isinstance(data, str):
            data = json.loads(data)
        return Decision.model_validate(data), None
    except json.JSONDecodeError as e:
        return None, f"Your answer is not a valid JSON {e}."
    except ValidationError as e:
        problems = [f"{'.'.join(str(p) for p in err['loc']) or 'decision'}: {err['msg']}" for err in e.errors()]
        return None, "Invalid decision, fix and submit again\n- " + "\n- ".join(problems)


# The below tests, were generated with the help of Claude
if __name__ == "__main__":
    # Test 1: a valid decision (code given without dot, gets normalised)
    ok = {
        "top3": [{"code": "480593", "confidence": 0.7}, {"code": "480640", "confidence": 0.2}],
        "gri_applied": ["GRI 1", "GRI 6"],
        "notes_cited": [{"scope": "chapter", "ref": "48", "number": 7,
                         "how_applied": "Paper fitting several of 4801-4811 goes to the last in numerical order."}],
        "characteristics_used": ["Grammage (g/m2)", "Description (EN)"],
        "defer": False,
        "justification": "Uncalendered paperboard of 500 g/m2, not further worked than Note 3 allows; "
                         "elimination downward from 4811 leads to 480593.",
    }
    d, err = parse_decision(ok)
    print("valid:", d.top1, d.top1_conf, err)

    # Test 2: several errors at once -> one readable message for the agent
    bad = {**ok, "top3": [{"code": "4805", "confidence": 0.5}, {"code": "4806.40", "confidence": 0.8}],
           "defer": True}
    print(parse_decision(bad)[1])

    # Test 3: the tool schema the LLM sees
    print(json.dumps(submit_decision, indent=2)[:1500])

    # Test 4 ("Done when"): one real call with a dummy unit, forced to answer via submit_decision
    import sys
    from pathlib import Path
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.append(str(root_dir))
    from llm.client import complete
    unit = "Description (EN): uncoated PAPER Board EK410-1100 76X280X1100 mm\nGrammage (g/m2): 500"
    r = complete([{"role": "system", "content": "Classify the product into an HS 2022 subheading."},
                  {"role": "user", "content": unit}],
                 tools=[submit_decision],
                 tool_choice={"type": "function", "function": {"name": "submit_decision"}},
                 model="gpt")
    d, err = parse_decision(r.tool_calls[0].arguments)
    print("LLM decision:", d.model_dump() if d else err)