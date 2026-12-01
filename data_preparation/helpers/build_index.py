"""
This script generates a search index for the agent tool search_nomenclature from the excel hs_nomenclature_2022.xlsx.
This is run beforehand so that the agent can just load the saved files and does not need to rebuild the index each time.
"""

##### IMPORTS
import pandas as pd
import pickle
from rank_bm25 import BM25Okapi
import hashlib
import datetime
import json
import sys
from pathlib import Path

# I need to add the project root directory (BachelorThesis_Code) to Python's path.
# build_index.py sits one folder below it (e.g. data_preparation/), so the root is the parent of this folder.
root_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root_dir))

from tools.embeddings import embed, EMB_DEPLOYMENT, EMB_MODEL_VERSION, API_VERSION
from tools.text import tokenize_many, TOKENIZER, TOKENIZER_DESC    # the one shared tokenizer (see tools/text.py)
#############


# Here I define the source and the indexed output location
ROOT = root_dir
source_path = str(ROOT / "data/nomenclature_2022/hs_nomenclature_2022.xlsx")
destination_path = str(ROOT / "data/nomenclature_2022/nomenclature_index.pkl")

# The tokenizer is NOT defined here anymore. A second local copy would silently differ from the one
# the search tool uses for queries, and BM25 only works if documents and queries are tokenized the same way.


# Here, I read the codes from the excel and leave NA values as empty entries
hs6 = pd.read_excel(source_path, "HS6", dtype=str).fillna("")
hs4 = pd.read_excel(source_path, "HS4", dtype=str).fillna("")
chapter = pd.read_excel(source_path, "Chapters", dtype=str).fillna("")

# To match the codes, I pad the chapter numbers to fill a 2-digit space
for df in (hs6, hs4, chapter):
    df["Chapter"] = df["Chapter"].str.zfill(2)
chapter_title = dict(zip(chapter.Chapter, chapter.Title))

# Now I extract the text to be indexed -> chapter title, sub-chapter, the path
hs6["search_text"] = (hs6.Chapter.map(chapter_title) + " | " + hs6.Subchapter + " | " + hs6["Index text"])
hs4["search_text"] = (hs4.Chapter.map(chapter_title) + " | " + hs4.Subchapter + " | " + hs4.Description)

# Here, I create an empty dictionary to collect the indices
index = {}
# Here, is the loop for embedding
for level, df in [("subheading", hs6), ("heading", hs4)]:
    # A tracker
    print(f"Embedding {len(df)} {level}s")
    index[level] = {
        "df": df,
        # BM25 over the tokenized texts (tokenize_many handles the whole column in one batch)
        "bm25": BM25Okapi(tokenize_many(df["search_text"].to_list())),
        # Here is the OpenAI embedding
        "emb": embed(df["search_text"].to_list())
    }
index["chapter_title"] = chapter_title

# Next, for safety, reporducibility and documentation sake, e.g. the tool refusing to run, since the index and the query use different models i record how the index was made
index["meta"] = {
    "source_file": source_path, # This is the path of the excel file it was built from
    "source_sha256": hashlib.sha256(open(source_path, "rb").read()).hexdigest(), # This records the file's contents, by reading the file's raw bytes, computing the SHA-256 and returning it as readable text
    "nomenclature": "HS 2022 (WCO)", # Records the nomenclature
    "embedding_deployment": EMB_DEPLOYMENT, # documents the embedding model on foundry
    "embedding_model_version": EMB_MODEL_VERSION, # documents its version
    "api_version": API_VERSION, # documents the Azure OpenAI API version
    "embedding_dim": int(index["subheading"]["emb"].shape[1]), # documents the length of each vector read from the embedding matrix (columns)
    "built_at": datetime.datetime.now().isoformat(timespec="seconds"), # records when the index was built
    "tokenizer": TOKENIZER,  # short name of the tokenizer, the search tool compares it with tools/text.py
    "tokenizer_description": TOKENIZER_DESC,  # how the BM25 texts were tokenized
}

# Now, I save the complete index, the tables, the BM25 models, the embedding vectors and the metadata, as one binary file
with open(destination_path, "wb") as f:
    pickle.dump(index, f)

# I also save the metadata in isolation as a json file, so that I can open it in an editor
with open(destination_path.replace(".pkl", "_meta.json"), "w") as f:
    json.dump(index["meta"], f, indent=2)

# A final report for checking
print("Index built:", len(hs6), "subheadings,", len(hs4), "headings")
print(json.dumps(index["meta"], indent=2))