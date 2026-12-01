"""
This script translates the contents of the columns "Expert Condition" and "Weidmann Condition"
in an Excel file from German to English. No other columns (and no headers) are translated.
It uses the Azure OpenAI chat model configured in .env (CHAT_DEPLOYMENT).

Each distinct value is translated only once, and translations are cached in a JSON file,
so running the script again or on another file with the same values costs nothing extra.
"""


##### IMPORTS
import argparse
import json
import os
import re
from copy import copy
from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries
from dotenv import load_dotenv
from openai import AzureOpenAI
#############

load_dotenv()

CHAT_DEPLOYMENT = os.environ.get("GPT_DEPLOYMENT")
CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "cached_prompts" / "translation_cache.json"
USAGE_LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "ai_usage_log" / "ai_usage_translation_log.csv"
BATCH_SIZE = 50

MAX_EXCEL_COLUMNS = 16384

# The only columns whose contents are translated
COLUMNS_TO_TRANSLATE = ["Expert Condition", "Weidmann Condition", "GIR and Chapter or Heading Notes"]

# Prices in CHF per 1 million tokens for the gpt deployment (gpt-5.4 Global)
# Cached input tokens are billed at a discount on Azure; if no cached price is set, the input price is used.
PRICE_INPUT = 2.08
PRICE_CACHED = 0.21
PRICE_OUTPUT = 12.46


class UsageTracker:
    """
    This class adds up the tokens of every model call and converts them into CHF.
    """

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0

    def add(self, usage):
        if usage is None:
            return
        self.calls += 1
        self.input_tokens += usage.prompt_tokens or 0
        self.output_tokens += usage.completion_tokens or 0
        details = getattr(usage, "prompt_tokens_details", None)
        self.cached_tokens += (getattr(details, "cached_tokens", 0) or 0) if details else 0

    def cost_chf(self):
        """Returns the cost in CHF, or None if the prices are not configured."""
        if PRICE_INPUT is None or PRICE_OUTPUT is None:
            return None
        uncached = self.input_tokens - self.cached_tokens
        return (uncached * float(PRICE_INPUT)
                + self.cached_tokens * float(PRICE_CACHED)
                + self.output_tokens * float(PRICE_OUTPUT)) / 1_000_000

    def summary(self):
        cost = self.cost_chf()
        cost_text = f"{cost:.4f} CHF" if cost is not None else "unknown (set CHAT_PRICE_*_CHF_PER_1M in .env)"
        return (f"AI usage: {self.calls} calls, {self.input_tokens} input tokens "
                f"({self.cached_tokens} cached), {self.output_tokens} output tokens, "
                f"total {self.input_tokens + self.output_tokens} tokens, cost {cost_text}")

    def log(self, input_file, output_file):
        """Appends this run to the usage log CSV, so the total spend can be added up later."""
        cost = self.cost_chf()
        row = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "script": Path(__file__).name,
            "deployment": CHAT_DEPLOYMENT,
            "input_file": str(input_file),
            "output_file": str(output_file),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "price_input_chf_per_1m": PRICE_INPUT,
            "price_cached_input_chf_per_1m": PRICE_CACHED,
            "price_output_chf_per_1m": PRICE_OUTPUT,
            "cost_chf": round(cost, 6) if cost is not None else None,
        }])
        USAGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(USAGE_LOG_PATH, mode="a", header=not USAGE_LOG_PATH.exists(), index=False)

SYSTEM_PROMPT = (
    "You translate German texts from customs tariff classification (Harmonized System, HS) "
    "of an industrial company's materials into English. The texts are conditions and reasoning "
    "for choosing an HS code, e.g. 'wenn nicht schichtgeklebt' or references like 'Anm. 3 zu Kap. 48'. "
    "Use the official English HS/WCO terminology (e.g. 'Anm.' = 'Note', 'Kap.' = 'Chapter', "
    "'Position' = 'heading', 'Unterposition' = 'subheading'). "
    "Keep HS codes, part numbers, units, dimensions and abbreviations you cannot resolve unchanged. "
    "If a text is already English or has nothing to translate, return it unchanged. "
    "You receive a JSON object mapping ids to German texts. Reply only with a JSON object "
    "that maps the same ids to their English translations."
)


def load_cache():
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def translate_batch(client, texts, tracker):
    """
    This function sends one batch of texts to the model and returns their translations in the same order.
    """
    payload = {str(i): t for i, t in enumerate(texts)}
    response = client.chat.completions.create(
        model=CHAT_DEPLOYMENT,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    # I record the tokens before parsing, so a call with a broken reply is still counted
    tracker.add(response.usage)
    result = json.loads(response.choices[0].message.content)
    # If the model drops an id, I keep the original text instead of failing
    return [result.get(str(i), t) for i, t in enumerate(texts)]


def translate_values(client, values, cache, tracker):
    """
    This function translates every distinct value that is not cached yet and returns a full mapping.
    """
    todo = sorted({v for v in values if v not in cache})
    print(f"{len(values)} distinct values, {len(todo)} to translate ({len(values) - len(todo)} cached)")

    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i:i + BATCH_SIZE]
        for original, translated in zip(batch, translate_batch(client, batch, tracker)):
            cache[original] = translated
        # I save after each batch so an interruption does not lose finished work
        save_cache(cache)
        print(f"  translated {min(i + BATCH_SIZE, len(todo))}/{len(todo)} | "
              f"{tracker.input_tokens + tracker.output_tokens} tokens so far")

    return {v: cache[v] for v in values}


def find_header(ws, max_rows=10):
    """
    This function looks for the row (within the first rows) that contains all columns to translate.
    It returns (header_row, {column name: column index}) or None if the sheet does not have them.
    """
    for row in ws.iter_rows(min_row=1, max_row=min(max_rows, ws.max_row)):
        # I strip the header names, since Excel headers often have stray spaces
        names = {str(c.value).strip(): c.column for c in row if c.value is not None}
        if all(col in names for col in COLUMNS_TO_TRANSLATE):
            return row[0].row, {col: names[col] for col in COLUMNS_TO_TRANSLATE}
    return None


def shift_ref(ref, col):
    """
    This function shifts every column letter in a cell reference like 'L1:L301' or '$I$282'
    one to the right if it lies after `col` (used after inserting a column after `col`).
    """
    def shift(match):
        dollar, letters = match.group(1), match.group(2)
        i = column_index_from_string(letters)
        return f"{dollar}{get_column_letter(i + 1) if i > col else letters}"
    return re.sub(r"(\$?)([A-Z]{1,3})(?=\$?\d)", shift, ref)


def shift_column_dimensions(ws, col):
    """
    This function moves the column width/hidden/style entries one to the right for every column after `col`,
    because openpyxl's insert_cols does not do that. Entries can cover a range of columns (min..max),
    e.g. one entry for 'BI to the end of the sheet', so I shift the ranges instead of splitting them.
    """
    shifted = []
    for letter, d in list(ws.column_dimensions.items()):
        lo = d.min or column_index_from_string(letter)
        hi = d.max or lo
        if lo > col:
            lo, hi = lo + 1, hi + 1
        elif lo <= col < hi:
            hi += 1  # the range contains the new column, so it simply grows by one
        elif hi == col:
            # The range ends at `col`: the new column gets its own copy (same width and style, never hidden)
            new = copy(d)
            new.index, new.min, new.max, new.hidden = get_column_letter(col + 1), col + 1, col + 1, False
            shifted.append(new)
        # Excel has at most 16384 columns; anything beyond that makes the file invalid
        if lo > MAX_EXCEL_COLUMNS:
            continue
        d.index, d.min, d.max = get_column_letter(lo), lo, min(hi, MAX_EXCEL_COLUMNS)
        shifted.append(d)

    ws.column_dimensions.clear()
    for d in shifted:
        ws.column_dimensions[d.index] = d


def insert_column_after(ws, col, header_row, header):
    """
    This function inserts an empty column right after `col`, copies the style of `col` into it,
    and shifts the column widths, the filter/sort settings and named cells so the rest of the sheet keeps its layout.
    """
    ws.insert_cols(col + 1)
    shift_column_dimensions(ws, col)

    # I copy the cell styles of the original column so header colours and wrapping match
    for r in range(1, ws.max_row + 1):
        source, target = ws.cell(r, col), ws.cell(r, col + 1)
        if source.has_style:
            target._style = copy(source._style)
    ws.cell(header_row, col + 1).value = header

    # I widen the filter so it also covers the new column, and move the saved sort settings with it.
    # Excel reports the file as corrupt if the saved sort does not match the filter range.
    af = ws.auto_filter
    if af.ref:
        min_col, min_row, max_col, max_row = range_boundaries(af.ref)
        if min_col <= col <= max_col:
            af.ref = f"{get_column_letter(min_col)}{min_row}:{get_column_letter(max_col + 1)}{max_row}"
        if af.sortState is not None:
            s_min_col, s_min_row, s_max_col, s_max_row = range_boundaries(af.sortState.ref)
            if s_min_col <= col <= s_max_col:
                s_max_col += 1
            af.sortState.ref = (f"{get_column_letter(s_min_col)}{s_min_row}:"
                                f"{get_column_letter(s_max_col)}{s_max_row}")
            for condition in af.sortState.sortCondition:
                condition.ref = shift_ref(condition.ref, col)
        for filter_column in af.filterColumn:
            # colId counts from the first column of the filter range
            if min_col + filter_column.colId > col:
                filter_column.colId += 1

    # I move named cells on this sheet (e.g. 'focus' = sample_300!$I$282) along with their columns
    for defined_name in ws.defined_names.values():
        if defined_name.attr_text:
            sheet_part, sep, ref = defined_name.attr_text.rpartition("!")
            if sep and sheet_part.strip("'") == ws.title:
                defined_name.attr_text = f"{sheet_part}!{shift_ref(ref, col)}"


def main():
    parser = argparse.ArgumentParser(
        description=f"Translate the columns {COLUMNS_TO_TRANSLATE} of an Excel file from German to English.")
    parser.add_argument("input", help="Path to the input .xlsx file")
    parser.add_argument("-o", "--output", help="Output path (default: <input>_en.xlsx)")
    parser.add_argument("--sheet", help="Sheet name (default: the first sheet that has both columns)")
    parser.add_argument("--replace", action="store_true",
                        help="Overwrite the columns instead of adding '<column>_en' next to them")
    args = parser.parse_args()

    if not CHAT_DEPLOYMENT:
        raise SystemExit("Set CHAT_DEPLOYMENT in .env to the name of your Azure chat model deployment.")

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_en.xlsx")
    if output_path.resolve() == input_path.resolve():
        raise SystemExit("The output file must be different from the input file.")

    # I edit the workbook with openpyxl instead of pandas, so all other sheets,
    # colours, column widths and filters are kept in the output file
    wb = openpyxl.load_workbook(input_path)
    sheet_names = [args.sheet] if args.sheet else wb.sheetnames
    if args.sheet and args.sheet not in wb.sheetnames:
        raise SystemExit(f"Sheet '{args.sheet}' not found. Available: {wb.sheetnames}")

    ws, found = None, None
    for name in sheet_names:
        found = find_header(wb[name])
        if found:
            ws = wb[name]
            break
    if not ws:
        raise SystemExit(f"No sheet in {sheet_names} has both columns {COLUMNS_TO_TRANSLATE}.")
    header_row, col_index = found
    print(f"Using sheet '{ws.title}' (header in row {header_row})")

    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    )
    cache = load_cache()
    tracker = UsageTracker()
    if PRICE_INPUT is None or PRICE_OUTPUT is None:
        print("Warning: CHAT_PRICE_INPUT_CHF_PER_1M / CHAT_PRICE_OUTPUT_CHF_PER_1M not set in .env, "
              "tokens are tracked but the CHF cost cannot be computed.")

    # I wrap the model calls so the usage is printed and logged even if the run fails or is interrupted
    try:
        run_translation(ws, header_row, col_index, args.replace, client, cache, tracker)
        wb.save(output_path)
        print(f"Saved to {output_path}")
    finally:
        print(tracker.summary())
        if tracker.calls:
            tracker.log(input_path, output_path)
            print(f"Usage logged to {USAGE_LOG_PATH}")


def run_translation(ws, header_row, col_index, replace, client, cache, tracker):
    """
    This function translates the cells of the chosen columns of the sheet in place.
    """
    data_rows = range(header_row + 1, ws.max_row + 1)

    # I collect the distinct non-empty strings across both columns, so each is translated once
    values = set()
    for col in col_index.values():
        for r in data_rows:
            v = ws.cell(r, col).value
            if isinstance(v, str) and v.strip():
                values.add(v.strip())
    mapping = translate_values(client, values, cache, tracker) if values else {}

    # I go from the rightmost column to the left, so inserting a column does not shift
    # the position of the columns I still have to handle
    for name, col in sorted(col_index.items(), key=lambda kv: kv[1], reverse=True):
        target = col
        if not replace:
            insert_column_after(ws, col, header_row, f"{name}_en")
            target = col + 1
        for r in data_rows:
            v = ws.cell(r, col).value
            ws.cell(r, target).value = mapping.get(v.strip(), v) if isinstance(v, str) and v.strip() else v


if __name__ == "__main__":
    main()
