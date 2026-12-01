"""
Here are the JSON schemas for the agent's tools for native function calling.
The LLM only sees the names, descriptions and parameters of the functions, not their implementation,
so the descriptions say what each tool does, when to use it and what it returns.
Parameter names must match the Python function arguments exactly.

Which tools the agent gets depends on the configuration (see get_tools):
  - default: the nomenclature tools + submit_decision
  - web=True: additionally web_search (restricted to the allowed domains in tools/web.py)
"""
##### IMPORTS #####
import sys
from pathlib import Path
# Sometimes the tools folder wasn't found, so I add the project root directory (BachelorThesis_Code) to Python's path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from tools.nomenclature import search_nomenclature, get_code, get_subheadings, get_notes
from tools.web import web_search
from llm.decision import submit_decision
###############

SEARCH_NOMENCLATURE = {
    "type": "function",
    "function": {
        "name": "search_nomenclature",
        "description": (
            "Search the HS 2022 nomenclature by product description (hybrid keyword and semantic search). "
            "Returns the best-matching headings or subheadings with their official texts. "
            "Write the query in tariff language: material, function and use, e.g. "
            "'electrical insulating parts of pressboard' rather than internal abbreviations. "
            "Recommended: search with level='heading' first to find candidate headings, "
            "then inspect them with get_subheadings. Use 'chapter' to restrict the search "
            "once you have a hypothesis. Results are candidates, not decisions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Product description in tariff language."},
                "chapter": {"type": "string",
                            "description": "Optional 2-digit chapter (01-97) to restrict the search to one chapter."},
                "level": {"type": "string", "enum": ["heading", "subheading"],
                          "description": "'heading' for 4-digit headings, 'subheading' for 6-digit subheadings. Default 'subheading'."},
                "k": {"type": "integer", "minimum": 1, "maximum": 20,
                      "description": "Number of results to return. Default 5."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

GET_CODE = {
    "type": "function",
    "function": {
        "name": "get_code",
        "description": (
            "Look up one HS 2022 code and return its official text, heading, chapter and parent groups, "
            "or exists=false if it is not a valid HS 2022 code. Use it to verify every candidate before "
            "submitting a decision. Accepts '8547.90', '854790', '8547' (heading) or 8/10-digit "
            "national codes (only the HS-6 part is checked)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "HS code, e.g. '8547.90'."},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}

GET_SUBHEADINGS = {
    "type": "function",
    "function": {
        "name": "get_subheadings",
        "description": (
            "List all 6-digit subheadings of one heading with their dash level and parent groups. "
            "Use it after choosing a heading to decide between its subheadings: under GRI 6, "
            "only subheadings at the same level are compared, and texts like 'Other' only make "
            "sense together with their parent group."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "heading_code": {"type": "string",
                                 "description": "4-digit heading, e.g. '4804'."},
            },
            "required": ["heading_code"],
            "additionalProperties": False,
        },
    },
}

GET_NOTES = {
    "type": "function",
    "function": {
        "name": "get_notes",
        "description": (
            "Get the legally binding HS 2022 notes of a chapter or section. Notes define terms and "
            "list exclusions, and take precedence over heading texts (GRI 1). Without 'number' you get "
            "a shortened overview of all chapter notes plus the notes of its section; call again with "
            "'number' (and 'note_type') to read one note in full. Check the notes before deciding "
            "between chapters, e.g. paper (Chapter 48) vs. insulating fittings (heading 8547), "
            "and cite the notes you relied on."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chapter": {"type": "string", "description": "Chapter, e.g. '48'."},
                "section": {"type": "string", "description": "Section, e.g. 'X'. Only if no chapter is given."},
                "number": {"type": "integer", "description": "Note number for the full text."},
                "note_type": {"type": "string", "enum": ["Note", "Subheading Note"],
                              "description": "Default 'Note'."},
            },
            "additionalProperties": False,
        },
    },
}

# Optional tool: only added in the "agent + web" configuration
WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search a fixed set of trusted websites (manufacturer and customs sources) to understand "
            "the product: what a material or trade name is, what it is made of, what it is used for. "
            "Write generic queries without internal identifiers. HS codes in results are masked; "
            "classify with the nomenclature tools, not with search results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Generic search query, e.g. 'pressboard transformer insulation'."},
                "k": {"type": "integer", "minimum": 1, "maximum": 10,
                      "description": "Number of results. Default 5."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

# Optional: Here I define the tool schema for the agent to be able to use the knn model
SIMILAR_MATERIALS = {
    "type": "function",
    "function": {
        "name": "similar_materials",
        "description": "Find previously similar coded materials compared to the current one, with the HS code currently used in SAP. These are used as precedents and they show how similar products were classified, which can be wrong so need to be rechecked against the nomenclature and notes",
        "parameters": {
            "type": "object",
            "properties": {"k": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of similar materials, default is 5"}},
            "additionalProperties": False,
        },
    },
}


# The nomenclature tools every agent configuration gets
NOMENCLATURE_SCHEMAS = [SEARCH_NOMENCLATURE, GET_CODE, GET_SUBHEADINGS, GET_NOTES]

# Name -> Python function: the agent loop uses this to execute a tool call
NOMENCLATURE_FUNCTIONS = {
    "search_nomenclature": search_nomenclature,
    "get_code": get_code,
    "get_subheadings": get_subheadings,
    "get_notes": get_notes,
}


def get_tools(web: bool = False, knn: bool = False) -> tuple[list[dict], dict]:
    """
    This function returns the tools for one configuration:
      schemas   = what the LLM sees (passed as tools= in the API call)
      functions = what the agent loop executes (name -> Python function)
    submit_decision is always added last. It has no Python function: the agent loop recognises
    it by name, validates the decision with parse_decision and ends the loop.
    """
    schemas = list(NOMENCLATURE_SCHEMAS)          # copy, so the module-level list is never changed
    functions = dict(NOMENCLATURE_FUNCTIONS)

    if web:
        schemas.append(WEB_SEARCH)
        functions["web_search"] = web_search
    if knn:
        schemas.append(SIMILAR_MATERIALS)

    schemas.append(submit_decision)
    return schemas, functions


if __name__ == "__main__":
    # Quick check: tool names per configuration, and that every tool except submit_decision has a function
    for web in (False, True):
        schemas, functions = get_tools(web=web)
        names = [s["function"]["name"] for s in schemas]
        missing = [n for n in names if n != "submit_decision" and n not in functions]
        print(f"web={web}: {names} | missing functions: {missing or 'none'}")