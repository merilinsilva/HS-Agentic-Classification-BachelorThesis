"""
This script contains all functions that are needed to work with the nomenclature, 
such as searching the nomenclature index, getting the code from it, getting the subheadings and it's notes.
"""

#####IMPORTS
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import re
import pandas as pd

# Sometimes I had the problem that the file of tools, weren't found so I add the project root directory (BachelorThesis_Code) to Python's path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

# Own modules, with same tokenizer used for the index and the embedding settings
from tools.text import tokenize
from tools.embeddings import EMB_DEPLOYMENT, EMB_MODEL_VERSION, embed
############

# Next the paths are defined
base_path = Path(__file__).resolve().parents[1]  # repository root, derived from this file's location
nomenclature_index_path = base_path / "data/nomenclature_2022/nomenclature_index.pkl"
notes_path = base_path / "data/nomenclature_2022/hs_notes_2022.xlsx"


############# Search nomenclature function ######################


# Next I initiate the index, which is loaded at first use and kept in memory.
index = None


def load_index():
    '''
    This function loads the nomenclature index. It has a sanity check to see if the same embedding model was used
    '''
    global index

    if not index:
        # If it is not loaded, yet we read the file in bytes
        with open(nomenclature_index_path, "rb") as f:
            index = pickle.load(f)
        meta_data = index["meta"]

        # Here, I check that the embedding models are the same
        if (meta_data["embedding_deployment"], meta_data["embedding_model_version"]) != (EMB_DEPLOYMENT, EMB_MODEL_VERSION):
            raise ValueError("The index embedding model does not match the query model!")

    return index

def rrf(rankings, k=60, depth=100):
    """
    This function defines the reciprocal rank fusion, where each row received 1/(k + rank) per ranking 

    """
    scores = {}

    for ranking in rankings:
        for pos, i in enumerate(ranking[:depth]):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + pos + 1)
    # Sorts the score in an descending manner by the value
    return sorted(scores, key=scores.get, reverse=True)


def cut(s, n):
    """
    This function truncates text to n characters so that tool results remain small in practice
    """
    s = str(s)

    if len(s) <= n:
        return s
    else:
        return s[:n].rstrip() + "..."

def search_nomenclature(query: str, chapter: str | None = None, level: str = "subheading", k: int = 5) -> str:
    """
    This function returns the top K matches of the HS 2022 nomenclature for a given query as json.
    """

    # First, I use the previously defined function to load the index 
    index = load_index()

    # Since I am looking for subheadings or headings, I make sure that they are in the level
    if level not in ("subheading", "heading"):
        return json.dumps({"error": "level must be a subheading or heading"})

    # Here, I extract the level: subheading or heading
    current_level  = index[level]
    df, bm25, emb = current_level["df"], current_level["bm25"], current_level["emb"]

    # First I get the scores for each nomenclature row agains the tokenized query
    # The general tokenizer is used that was also used for the nomenclature 2022
    bm25_scores = bm25.get_scores(tokenize(query))

    # Next, I do a cosine similarity with L2-normalized vectors
    # Here, I embed the query and get its vector. This vector is used for a dot product with the embedded nomenclature 
    query_vector = embed([query])[0]
    embedding_scores = emb @ query_vector

    # Next, I set the probability of excluded rows (outside of the defined chapter argument, if defined) to -inf, so they do not get considered in the rankings
    if chapter:
        mask = (df["Chapter"] != str(chapter).zfill(2)).to_numpy()
        bm25_scores = np.where(mask, -np.inf, bm25_scores)
        embedding_scores = np.where(mask, -np.inf, embedding_scores)


    # Next, I rank the similarities and fuse them
    bm25_rank = np.argsort(-bm25_scores)
    embedding_rank = np.argsort(-embedding_scores)
    # Here, I utilize the reciprocal rank fusion function to fuse the rankings
    fused = rrf([bm25_rank, embedding_rank])

    # For sections not in the defined chapter (if defined), the rows are skipped fully
    if chapter:
        fused = [row for row in fused if not mask[row]]

    # I now extract the top K results
    top = fused[:k]

    # Finally, I create a compact result per row
    titles = index["chapter_title"]
    results = []

    for entry in top:
        result = df.iloc[entry]

        if level == "subheading":
            results.append({
                "code": result["HS6"],
                "chapter": f'{result["Chapter"]} {titles.get(result["Chapter"], "")}',
                "subchapter": result["Subchapter"] or None,
                "heading": cut(heading_text(result["HS4"]), 200), # shortend to 200 characters
                "subheading": cut(result["Full Description"], 300),
            })
        else: # This condition is hit, if the level is an heading
            results.append({
                "code": result["HS4"],
                "chapter": f'{result["Chapter"]} {titles.get(result["Chapter"], "")}',
                "text": cut(result["Description"], 300)
            })
    # Finally, this function returns the query, level, the chapter if not None, and the top k results, allowing also non-ascii characters [ä, é, etc.]
    return json.dumps({"query": query, "level": level, "chapter_filter": chapter, "results": results}, ensure_ascii=False)

############# Get code function ######################

# Here I initialize the lookup tables for get_code, which are built once at first use -> code digits = table rows
lookup = None

def digits_only(x: str) -> str:
    """
    This function normalizes the input code to only digits, so that it can be looked up in the nomenclature index and more.
    """
    # I added an extra str(), since I want to reuse this function for the chapter and section, which are integers in the notes table, but I want to normalize them to 2 digits.
    return re.sub(r"\D", "", str(x))

def build_lookup():
    """
    This function builds the lookup tables for get_code, which are built once at first use -> code digits = table rows
    """
    global lookup
    
    if lookup is None:
        # Reuses the previously defined load_index function to load the nomenclature index
        index = load_index()
        # Now I get the dataframes for the subheadings and headings, and build the lookup tables for both
        hs6_df = index["subheading"]["df"]
        hs4_df = index["heading"]["df"]
        # And I
        lookup = {
            "hs6": {digits_only(code).zfill(6): row for code, row in zip(hs6_df["HS6 (dotted)"], hs6_df.to_dict(orient="records"))},
            "hs4": {digits_only(code).zfill(4): row for code, row in zip(hs4_df["HS4"], hs4_df.to_dict(orient="records"))},
        }
    # For safety, I return the lookup table, so that it can be used in the get_code function
    return lookup

def heading_text(hs4_code: str) -> str:
    """
    This function returns "<HS4> <heading description>" for a heading, e.g. "8547 Insulating fittings for ...".
    The "Heading" column of the HS6 sheet only holds the dotted code (85.47), so the text comes from the HS4 table.
    """
    code = digits_only(hs4_code).zfill(4)
    row = build_lookup()["hs4"].get(code)
    return f"{code} {row['Description']}" if row is not None else code




def get_code(code: str) -> str:
    """
    This function gets, given a HS-6 code, the official nomenclature text, the heading, the chapter, the sub-chapter, and a boolean for if the code exists or not.
    The function doesnt need search, nor embeddings, since it's a direct lookup in the nomenclature index. 
    It normalizes the input code, it looks up the code in the HS6 or HS4 table and returns the relevant information.
    Args:
        code (str): HS-6 code to be searched for
    """
    # Here, I load the lookup tables, which are built once at first use
    table = build_lookup()
    titles = load_index()["chapter_title"]

    # Now I normalize the input code to only digits, so that it can be looked up in the nomenclature index.
    code_digits = digits_only(code)

    # If there are a odd number of digits, I pad it with a leading zero, so that it can be looked up in the nomenclature index.
    if len(code_digits) % 2 == 1:
        code_digits = code_digits.zfill(len(code_digits) + 1)

    # National codes are reduced to the first 6 digits, so that they can be looked up in the nomenclature index.
    note = None
    if len(code_digits) > 6:
        note = f"National code reduced to {code_digits[:6]}"
        code_digits = code_digits[:6]

    # In the case of 4 digits, I look up the code in the HS4 table, and in the case of 6 digits, I look up the code in the HS6 table.
    if len(code_digits) == 4:
        row = table["hs4"].get(code_digits)
        if row is not None:
            return json.dumps({
                "code": f"{code_digits[:2]}.{code_digits[2:]}",
                "exists": True,
                "level": "heading",
                "chapter": f'{row["Chapter"]} {titles.get(row["Chapter"], "")}',
                "subchapter": row["Subchapter"] or None,
                "text": row["Description"],
                "hint": "Use get_subheading to see the HS6 subheadings under this heading.",
                
            }, ensure_ascii=False)

        return json.dumps({
            "code": code_digits,
            "exists": False,
            "level": "heading",
            "message": f"Heading {code_digits[:2]}.{code_digits[2:]} does not exist in the nomenclature index."
        }, ensure_ascii=False)

    # If a code isnt 4 nor 6 digits, I return a json with the code and a message
    if len(code_digits) != 6:
        return json.dumps({
            "code": code_digits,
            "exists": False,
            "level": "heading",
            "message": f"Code {code_digits} is not a valid HS4 or HS6 code."
        }, ensure_ascii=False)

    # If the code is 6 digits, I look up the code in the HS6 table
    row = table["hs6"].get(code_digits)
    # If the subheading doesnt exist, I check whether at leadt its heading exists, for outdated codes
    if row is None:
        heading_exists = code_digits[:4] in table["hs4"]
        return json.dumps({
            "code": f"{code_digits}",
            "exists": False,
            "level": "subheading",
            "message": f"Subheading {code_digits} does not exist in the nomenclature index.",
            "heading_exists": heading_exists,
            "hint": (f"Heading {code_digits[:4]} exists, but subheading {code_digits} does not. "
                     "Use get_subheadings to see the HS6 subheadings under this heading.") if heading_exists else None,
            "note": note,
        }, ensure_ascii=False)

    # Finally, if the subheading exists, I return the relevant information
    return json.dumps({
        "code": row["HS6"],
        "exists": True,
        "level": "subheading",
        "chapter": f'{row["Chapter"]} {titles.get(row["Chapter"], "")}',
        "subchapter": row["Subchapter"] or None,
        "heading": heading_text(row["HS4"]),
        "parent_groups": row["Parent groups"] or None,
        "text": row["Description"],
        "note": note,
    }, ensure_ascii=False)

############### Get_subheadings function ######################

def get_subheadings(heading_code: str) -> str:
    """
    This function gets, given a HS-4 heading code, the official nomenclature text, the chapter, the sub-chapter, and a list of all subheadings under this heading.
    The function doesnt need search, nor embeddings, since it's a direct lookup in the nomenclature index. 
    It normalizes the input code, it looks up the code in the HS4 table and returns the relevant information.
    Args:
        heading_code (str): HS-4 code to be searched for
    """
    # Here, I load the lookup tables, which are built once at first use
    table = build_lookup()
    titles = load_index()["chapter_title"]

    # Now I normalize the input code to only digits, so that it can be looked up in the nomenclature index.
    code_digits = digits_only(heading_code)

    # If there are a odd number of digits, I pad it with a leading zero, so that it can be looked up in the nomenclature index.
    if len(code_digits) % 2 == 1:
        code_digits = code_digits.zfill(len(code_digits) + 1)

    # National codes are reduced to the first 4 digits, so that they can be looked up in the nomenclature index.
    note = None
    if len(code_digits) > 4:
        note = f"National code reduced to {code_digits[:4]}"
        code_digits = code_digits[:4]

    # If the code isnt 4 digits, I return a json with the code and a message
    if len(code_digits) != 4:
        return json.dumps({
            "code": code_digits,
            "exists": False,
            "level": "heading",
            "message": f"Code {code_digits} is not a valid HS4 code."
        }, ensure_ascii=False)

    # If the code is 4 digits, I look up the code in the HS4 table
    row = table["hs4"].get(code_digits)
    # If the heading doesnt exist, I return a json with the code and a message
    if row is None:
        return json.dumps({
            "code": f"{code_digits}",
            "exists": False,
            "level": "heading",
            "message": f"Heading {code_digits} does not exist in the nomenclature index.",
        }, ensure_ascii=False)

    # If the heading exists, I get all subheadings under this heading
    subheadings = [sub for sub in table["hs6"].values()
               if digits_only(sub["HS4"]).zfill(4) == code_digits]

    # Finally, I return the relevant information
    return json.dumps({
        "code": row["HS4"],
        "exists": True,
        "level": "heading",
        "chapter": f'{row["Chapter"]} {titles.get(row["Chapter"], "")}',
        "subchapter": row["Subchapter"] or None,
        "text": row["Description"],
        "subheadings": [{
            "code": sub["HS6 (dotted)"],
            "dash_level": sub["Dash level"],
            "parent_groups": sub["Parent groups"] or None,
            "text": sub["Description"],
        } for sub in subheadings],
        "note": note,
    }, ensure_ascii=False)

############ Get notes function ######################

# Here the notes table is loaded once at first use, and kept in memory
_notes_df = None

# Here are which chapters belong to which section, which is fixed by HS and chapter 77 is reserved for special codes, so it is not assigned to any section
# Source: https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/hs-nomenclature-2022-edition/hs-nomenclature-2022-edition.aspx
_section_map = {}

for sec, (first, last) in {
    "I": (1, 5),
    "II": (6, 14),
    "III": (15, 15),
    "IV": (16, 24),
    "V": (25, 27),
    "VI": (28, 38),
    "VII": (39, 40),
    "VIII": (41, 43),
    "IX": (44, 46),
    "X": (47, 49),
    "XI": (50, 63),
    "XII": (64, 67),
    "XIII": (68, 70),
    "XIV": (71, 71),
    "XV": (72, 83),
    "XVI": (84, 85),
    "XVII": (86, 89),
    "XVIII": (90, 92),
    "XIX": (93, 93),
    "XX": (94, 96),
    "XXI": (97, 97),
}.items():
    for chap in range(first, last + 1):
        _section_map[str(chap).zfill(2)] = sec

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
         "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI"]

def load_notes():
    """
    This function loads the notes table, which is loaded once at first use and kept in memory.
    """
    global _notes_df

    # Here, I load the notes table, which is loaded once at first use and kept in memory.
    if _notes_df is None:

        _notes_df = pd.read_excel(notes_path, dtype=str).fillna("")
        _notes_df["Number"] = _notes_df["Number"].astype(int)
        # Here I normalize the chapter numbers to 2 digits, so that they can be looked up in the notes table.
        _notes_df["Chapter"] = (_notes_df["Chapter"].str.replace(r"\.0$", "", regex=True)
                        .str.zfill(2).where(_notes_df["Chapter"] != "", ""))
    return _notes_df

def format_notes(rows, full:bool, preview_chars: int= 300) -> list[dict]:
    """
    This function turns note rows into a compact list. In the overview each text is shortend,
    so the agent sees what every note is about without filling the context.
    """
    return [
        {
            "type": row["Note type"],
            "number": row["Number"],
            "text": row["Text"] if full else cut(row["Text"], preview_chars)}
            for i, row in rows.iterrows()
    ]


def get_notes(chapter: str | None=None, section: str | None = None, number: int | None = None, note_type:str = "Note") -> str:
    """
    This function returns the legal notes of a chapter or section of the HS 2022 as a json.

    If there isnt "number", the function returnes an overview with all notes, each shortened, and the notes of the section the chapter belongs to.
    With number, the function returns the full text of the note.

    Args:
        chapter (str | None): Chapter number to be searched for
        section (str | None): Section number to be searched for
        number (int | None): Note number to be searched for
        note_type (str): 'Note' or 'Subheading Note'
    """
    # Here, I load the notes table, which is loaded once at first use and kept in memory.
    table = load_notes()

    # First I normalize the chapter and section to 2 digits, so that they can be looked up in the notes table.
    if chapter:
        digit = digits_only(chapter)

        if len(digit) % 2 == 1:
            digit = digit.zfill(len(digit) + 1)

        chapter = digit[:2]

        if chapter not in _section_map:
            return json.dumps({"error": f"Chapter {chapter} is not a valid chapter in the HS 2022."})

        section = _section_map[chapter]

    elif section:
        # Accept both roman ('X') and arabic ('10' or 10) numerals
        section = str(section).strip().upper()
        # If the section is a digit, I convert it to roman numerals, and check if it is a valid section in the HS 2022.
        if section.isdigit() and 1 <= int(section) <= 21:
            section = ROMAN[int(section)]
        # If the section is not a valid roman numeral, I return an error message.
        if section not in ROMAN[1:]:
            return json.dumps({"error": f"Section {section} is not a valid section in the HS 2022."})
    # Here I handle the case where both chapter and section are provided, which is not allowed
    else:
        return json.dumps({"error": "Either chapter or section must be provided."})

    # The next line filters the notes table to only include the rows that match the provided chapter or section, and the note type. If chapter is provided, it filters by chapter, otherwise it filters by section. If number is provided, it further filters to only include the row with that number.
    chapter_rows = table[(table["Scope"] == "Chapter") & (table["Chapter"] == chapter)] if chapter else table.iloc[0:0]
    # Here I filter the notes table to only include the rows that match the provided section and note type. If number is provided, it further filters to only include the row with that number.
    section_rows = table[(table["Scope"] == "Section") & (table["Section"] == section)] 

    # Here I handle the first case, where the full text of one note is requested
    if number is not None:
        # The number refers to the chapter's notes if a chapter is provided, otherwise it refers to the section's notes. I filter the rows accordingly.
        rows = chapter_rows if chapter else section_rows
        hit = rows[(rows["Number"] == int(number)) & (rows["Note type"] == note_type)]
        # If the note is not found, I return an error message. Otherwise, I return the full text of the note.
        if hit.empty:
            return json.dumps({"error": f"Note {number} of type {note_type} not found in {'chapter ' + chapter if chapter else 'section ' + section}."})
        # This line takes the first row of the filtered table hit, which should be the only row, and returns a json with the scope, chapter, section, type, number and text of the note.
        row = hit.iloc[0]
        return json.dumps({
            "scope": "chapter" if chapter else "section",
            "chapter": chapter,
            "section": section,
            "type": row["Note type"], 
            "number": int(row["Number"]),
            "text": row["Text"],
        }, ensure_ascii=False)

    # Here I handle the second case, where an overview of all notes is requested. 
    result ={
        "chapter": chapter,
        "section": section,
        "chapter_notes": format_notes(chapter_rows, full=False) if chapter else None,
        "section_notes": format_notes(section_rows, full=False),
        "hint": "Texts are shortened, call get_notes again with number=N (and note_type='Note' or 'Subheading Note') to get the full text of a note.",
    }
    # Here I handle the case where a chapter is provided but has no notes, in which case I return a message indicating that the section notes still apply.
    if chapter and chapter_rows.empty:
        result["chapter_notes"] = []
        result["message"] = f"Chapter {chapter} has no chapter notes, the section notes still apply."

    return json.dumps(result, ensure_ascii=False)


if "__main__" == __name__:

    print("######### Search nomenclature function #########\n")

    # Here I test the search_nomenclature function with a query and a chapter filter, and print the results
    print(search_nomenclature("electrical insulating parts of pressboard for transformers"))
    print(search_nomenclature("kraft paper unbleached", chapter="48"))

    print("\n######### Get code function #########\n")

    # Here I test the get_code function with a HS-6 code, and print the results
    print(get_code("8547.90"))     # exists: true
    print(get_code("85479000"))    # exists: true + note "national code"
    print(get_code("8547"))        # heading + hint to get_subheadings
    print(get_code("9999.99"))     # exists: false, neither subheading nor heading
    print(get_code("10121"))       # leading zero restored -> 0101.21

    print("\n######### Get subheadings function #########\n")

    # Here I test the get_subheadings function with a HS-4 code, and print the results
    print(get_subheadings("8547"))  # exists: true, with subheadings
    print(get_subheadings("854790")) # exists: true, with subheadings + note "national code"
    print(get_subheadings("9999"))  # exists: false, heading does not exist

    print("\n######### Get notes function #########\n")
    # Here I test the get_notes function with a chapter and a section, and print the results
    print(get_notes(chapter="01"))
    print(get_notes(section="I"))
    print(get_notes(chapter="48"))
    # Chapter 77 is reserved for future use but belongs to Section XV.
    print(get_notes(chapter="77"))
