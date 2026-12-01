"""
This script tests different tokenizers for the BM25 in search nomenclature. 
This is done to see which tokenizer best retrieves the correct HS-code (6 digits).

This test is done on the dev set, once using only the material description and once with also the product hierarchy and the BOM components.
I test using embeddings only, then BM25 only and then a hybrid version where i use the reciprocal rank fusion of BM25 and the embeddings.

The embeddings do not depend on a tokenizer, so they only need to be run once. Additionally, the tokenizer sources can be run in batches, since
it will be done on a list of texts. The metrics then look at the integer ids.
"""


####### IMPORTS
import hashlib
import pickle
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import Stemmer        
from nltk.stem import PorterStemmer                           
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
import spacy
from transformers import AutoTokenizer
import tiktoken
###############

# Sometimes I had the problem that the file of tools, weren't found so I add the project root directory (BachelorThesis_Code) to Python's path
root_dir = Path(__file__).resolve().parents[2]   # helpers -> data_preparation -> BachelorThesis_Code
sys.path.append(str(root_dir))
# Now I import the stopwords and embeddings function
from tools.text import _STOP          # stop words of the current index tokenizer
from tools.embeddings import embed    # same embedding deployment as the index

# her I set the file paths
base_path = root_dir
target_dir = base_path / "data/weidmann_SAP_final_data/dev/"      
target_dir.mkdir(parents=True, exist_ok=True)

################ First I load the index that I had computed of the nomenclature
idx = pickle.load(open(base_path / "data/nomenclature_2022/nomenclature_index.pkl", "rb"))
# I extract the subheading
sub = idx["subheading"]
# i extract the subheading text
docs = sub["df"]["search_text"].tolist()                       # text BM25 indexes
# I get the codes
codes = sub["df"]["HS6"].astype(str).str.zfill(6).to_numpy()   # aligned with docs and sub["emb"]
# And keep unique ones
valid_codes = set(codes)                                       # all HS 2022 subheadings

# Here, I use factorize to obtain numeric representations of the codes, also for the 4-digit headings. Thus, I can compare ints and not the strings.
# The function returns a tuple containing: 
# 1. codes, which is an array of numbers that replace the original strings based on their positions in the unique list. Missing values = -1
# 2. uniques, which is an array containing disting unique items found in the original codes array. It is like a lookup key that tells me which text or category corresponds to each integer code
code_cat, code_uni = pd.factorize(codes)
hs4_cat, hs4_uni = pd.factorize(np.array([c[:4] for c in codes]))

## Now I read the devset and get the labels
# dtype=str keeps codes as text to avoid a float conversion like 85479000.0
dev_set = pd.read_excel(base_path / "data/weidmann_SAP_final_data/dev/sap_silver_dev.xlsx", dtype=str)
hs_cols = [c for c in dev_set.columns if c.startswith("HTS_")]    # one column per plant


def to_hs6(s: pd.Series) -> pd.Series:
    """
    This function makes sure the codes are standardized HS-6 codes 
    and impossible codes get turned into NaN.
    """
    # First I retain only digits
    d = s.str.replace(r"\D", "", regex=True)
    # Now I account for the case that the length is odd, which means a leading zero is missing
    d = d.where(d.str.len() % 2 == 0, "0" + d)    
    # If we now have less than 6 digits then it's NaN and we don't slice it      
    return d.str[:6].where(d.str.len() >= 6)            

# The correct label is the harmonized code across plants
dev_set["label"] = to_hs6(dev_set["Most Common Code"])

# Some materials got classified differently across plants and thus it would be interesting to check if the retrieved code matches more when the plants agree
# or not, because maybe the retrieved code matches one plant's entry
# I clean the plant codes
plant_hs6 = dev_set[hs_cols].apply(to_hs6)
# I count the codes across the plants
dev_set["n_plants"] = plant_hs6.notna().sum(axis=1)
# And I compute the ratio of the plants whose code equals the label (most common code)
dev_set["agreement"] = plant_hs6.eq(dev_set["label"], axis=0).sum(axis=1) / dev_set["n_plants"]

# Here I get the row count
n_start = len(dev_set)

# I remove any rows without a common code and log and invalid codes
dev_set = dev_set[dev_set["label"].notna()]
invalid = ~dev_set["label"].isin(valid_codes)
print(f"Labels not in HS 2022: {invalid.sum()} of {len(dev_set)} ({invalid.mean():.1%})")
dev_set = dev_set[~invalid]

############ Next I create queries that are used to look up the correct codes

# I make sure that the queries do not contain any material IDs nor |, since it will be used as a separator in query B
id_re = re.compile(r"\s-\s[\w.]+")      # " - E2I60.5161F", " - 000000000004001232"
pipe_re = re.compile(r"[*|]")            # '|' is reserved as the field separator in query B


def clean(s):
    """
    This function uses the previously defined regex to 
    remove ids and pipe symbols and use and empty string for NaN
    """

    if pd.isna(s):
        return ""
    return pipe_re.sub(" ", id_re.sub("", str(s))).strip()


# I count the rows again, since maybe some rows didnt have valid codes
n_before = len(dev_set)
# Duplicate materials are ignored
dev_set = dev_set.drop_duplicates(subset=["Material", "label"])
print(f"Duplicates removed: {n_before - len(dev_set)}")

# Query A: English short description only.
# Query B: + product hierarchy (PH2-PH4) + direct BOM components (Level 1).

query_cols = ["Material", "PH2 Text", "PH3 Text", "PH4 Text", "Level 1 Name"]
cleaned = {c: dev_set[c].map(clean).tolist() for c in query_cols}
dev_set["query_A"] = cleaned["Material"]
# Here I join the cleaned description, product hierarchy and bom into one query
dev_set["query_B"] = [" | ".join(p for p in parts if p) for parts in zip(*(cleaned[c] for c in query_cols))]

# Here I print how many entries have full plant agreement
print(f"Dev set: {len(dev_set)} of {n_start} materials, "
      f"{(dev_set['agreement'] == 1).sum()} with full plant agreement")

# I save all the queries
query_sets = {"A": dev_set["query_A"].tolist(), "B": dev_set["query_B"].tolist()}
# And the response codes
gold = dev_set["label"].tolist()
# I create a boolean mask to see which materials have agreeing codes 
full_agree = (dev_set["agreement"] == 1).to_numpy()      

# I compute the gold labels as integer ids (same id space as code_cat / hs4_cat)
gold_cat = pd.Index(code_uni).get_indexer(gold)
gold4_cat = pd.Index(hs4_uni).get_indexer([g[:4] for g in gold])


######## Next I define the tokenizer versions

# Single-string tokenizers are lifted with per_text(). Variants that need an
# optional package are built by a factory; register() skips them if it fails.

regex_tokens = re.compile(r"[a-z]+|\d+(?:[.,]\d+)?")     # words and numbers, decimals kept


def words(text: str) -> list[str]:
    """
    This function splits the query by using the previously defined regex
    """
    return regex_tokens.findall(text.lower())


def drop_stop(tokens: list[str], stop) -> list[str]:
    """
    With a list comprehension i drop any stopwords
    """
    return [t for t in tokens if t not in stop]


def per_text(fn):
    """
    This is a helper function to apply a tokenizer to a batch
    """
    return lambda texts: [fn(t) for t in texts]


def snowball(stop):
    """
    This function applies snowball stemming (a technique to truncate words down to their root form).
    I found out that it is called snowball, because of a small programming language designed for stemming algorithms :) -> https://snowballstem.org/

    This is used for the implementation C where we also stem words
    """
    stemmer = Stemmer.Stemmer("english")
    return lambda s: stemmer.stemWords(drop_stop(words(s), stop))


# Here I prepare the queries for each condition 
# A -> tokenized
# B -> + no stop words
# C -> + no stop words + stemmed

def make_raw():
    return per_text(words)


def make_stop_index():
    return per_text(lambda s: drop_stop(words(s), _STOP))


def make_snowball():                       # = current index tokenizer
    return per_text(snowball(_STOP))


def make_snowball_nltk_stop():
    return per_text(snowball(_STOP))


def make_porter():
    """
    Here, I try the NLTK Porter stemmer (older, less aggressive than Snowball).
    """
    ps = PorterStemmer()
    # pure-python stemmer: cache per word form
    stem = lru_cache(maxsize=None)(ps.stem)   
    return per_text(lambda s: [stem(t) for t in drop_stop(words(s), _STOP)])


def make_spacy_lemma():
    """
    This function defines the spacy tokenizer and lemmatizers so that
    spacy's own token boundaries are used and lemmas instead of stems
   
    Setup: pip install spacy && python -m spacy download en_core_web_sm
    """
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])   # not needed, slow

    def tok(texts):
        out = []
        for doc in nlp.pipe(texts, batch_size=256):
            lemmas = (t.lemma_.lower() for t in doc if not (t.is_punct or t.is_space))
            out.append([w for w in lemmas if w not in _STOP])
        return out
    return tok


def make_stem_bigrams():
    """
    To also include phrase matches, this function creates unigrams but also bigrams
    """
    
    base = snowball(_STOP)

    def one(s):
        t = base(s)
        return t + [f"{a}_{b}" for a, b in zip(t, t[1:])]
    return per_text(one)


def make_char_ngrams(n=4):
    """
    This function creates character n-grams inside word boundaries ('#fibre#' -> '#fib','fibr','ibre','bre#').
    Like this, no stemming is needed and it is resistent to inflections, compounds and typos
    """
    def one(s):
        out = []
        for w in drop_stop(words(s), _STOP):
            w = f"#{w}#"
            out += [w[i:i + n] for i in range(max(1, len(w) - n + 1))]
        return out
    return per_text(one)


def preclean(texts):
    """
    This function makes the words lowercase, removes stop words, and rejoins. It's the input for the subword tokenizers,
    so that only the segmentation differs from the other variants.
    """
    return [" ".join(drop_stop(words(t), _STOP)) for t in texts]


def make_wordpiece(model="bert-base-uncased"):
    """
    This function uses the HuggingFace WordPiece (BERT, where rare words split into pieces ('polyamide' -> 'poly', '##ami', '##de').
    """
    hf = AutoTokenizer.from_pretrained(model)

    def tok(texts):
        ids = hf(preclean(texts), add_special_tokens=False)["input_ids"]
        return [hf.convert_ids_to_tokens(i) for i in ids]
    return tok


def make_bpe(name="cl100k_base"):
    """
    This function uses tiktoken BPE (cl100k_base, the vocabulary of OpenAI's text-embedding-3 models).
    """
    enc = tiktoken.get_encoding(name)

    def tok(texts):
        out = []
        for ids in enc.encode_batch(preclean(texts)):
            # BPE pieces carry a leading space
            pieces = (enc.decode([i]).strip() for i in ids)  
            out.append([p for p in pieces if p])
        return out
    return tok

# I initialize a dictionary to store the tokenizer variants
VARIANTS = {}


def register(name, factory):
    """
    This function builds a variant and skips it (with a message) when a package or model is missing.
    """
    try:
        VARIANTS[name] = factory()
    except Exception as e:                   # ImportError, OSError (model download), ...
        print(f"[skip] {name}: {type(e).__name__}: {e}")


# Order = simple to complex. 
register("T0_raw",            make_raw)
register("T1_stop",           make_stop_index)
register("T2_snowball",       make_snowball)
register("T3_nltk_stop",      make_snowball_nltk_stop)
register("T4_porter",         make_porter)
register("T5_spacy_lemma",    make_spacy_lemma)
register("T6_stem_bigrams",   make_stem_bigrams)
register("T7_char4gram",      make_char_ngrams)
register("T8_wordpiece",      make_wordpiece)
register("T9_bpe_cl100k",     make_bpe)
print("Variants:", ", ".join(VARIANTS))

#############
# The normal rank_bm25 takes one query at a time and loops over the words in Python, which with many queries and tokenizers could be slow
# So I define a sparse version, where:
# - fit: computers the BM25 weight of every (word, subheading) pair once and stores it as a sparse table, which is mostly empty, since each subheading only contains a few words
# - rank: the queries become count tables and one matrix multiplication then gives the scores of every query against every subheading at once, sort then turns the scores into rankings 

class SparseBM25:
    """
    Okapi BM25 formula:
        score(q, d) = sum over query tokens t of
            idf(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avgdl))
    - the repeated query tokens count repeatedly, unknown tokens contribute 0
    - negative idf values are replaced by epsilon * mean(idf), exactly as in rank_bm25.

    """

    def __init__(self, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon

    def fit(self, docs_tok):
        """
        This function prepares the index and computes the BM25 weight for every (word, document)
        pair once.
        """
        # Here each token list is turned into a table: one row per document, one col per distinct word,
        # each cell defines how often a word occurs in the document.
        # analyzer=lambda toks: toks means that the texts are already split into tokens and to not tokenize again
        self.vec = CountVectorizer(analyzer=lambda toks: toks, dtype=np.float64)
        # docs x vocab term counts, I create a spare table that stores only the non-zero cells
        tf = self.vec.fit_transform(docs_tok).tocsr()    
        # here, i get the number of documents (the hs-subheadings)      
        self.n_docs = tf.shape[0]

        # Here I compute the length of each document in tokens and the average length
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = doc_len.mean()
        # Then I compute in how many document each word appears
        # I use tf.indices, since it lists the word of every non-zero cell. Each (dcoument, word) pair occurs once, so counting the words results in the document frequency
        df = np.bincount(tf.indices, minlength=tf.shape[1])    # number of docs containing each term

        # Here I compute the idf.
        # the result is negative for word that appear in more than half of the documents and are then replaced by a small pisitove number (a quarter of the average IDF)
        idf = np.log(self.n_docs - df + 0.5) - np.log(df + 0.5)
        idf[idf < 0] = self.epsilon * idf.mean()               # mean taken before the floor, as in rank_bm25

        # Replace counts by BM25 weights, only at the non-zero entries of the CSR matrix
        row = np.repeat(np.arange(self.n_docs), np.diff(tf.indptr))
        norm = self.k1 * (1 - self.b + self.b * doc_len[row] / avgdl)
        tf.data = idf[tf.indices] * tf.data * (self.k1 + 1) / (tf.data + norm)

        # Here I flip the table to words x documents: a query then picks out the rows of its words and 
        # then the multiplication in rank() adds up their weights per document
        self.Wt = tf.T.tocsr()                                  
        return self

    def rank(self, queries_tok, chunk=1000):
        """
        This function returns for every query all the documents sorted from best to worst match.
        The result is a int32 array of the shape [n_queries, n_docs].
        It is done in chunks to limit memory, since the score block of one chunk is chunk x n_docs numbers
        """
        # This is the query table, where each cell is how often the word occurs in the query. 
        # Words unknown to the index are dropped
        Q = self.vec.transform(queries_tok)                     # queries x vocab term counts

        # The output is one ranking (list of document indices) per query
        out = np.empty((Q.shape[0], self.n_docs), dtype=np.int32)

        # Here I go through the queries, 1000 at a time
        for s in range(0, Q.shape[0], chunk):
            # i do matrix multiplication for each query and document to sum over the query words and that sum is the BM25 score.
            # to_array turns the result into a normal dense array
            scores = (Q[s:s + chunk] @ self.Wt).toarray()

            # I sort documents by score, the highest first (minus sign reverses order!)
            # the argument "stable" keeps equal scores in document order, such as when nothing matches so that the result is the same on each run
            out[s:s + chunk] = np.argsort(-scores, axis=1, kind="stable")
        return out


#### Next the embedding cache, fusion, and metrics are defined

def cached_embed(queries, tag):
    """
    The function creates embeddings for a query set that are cached on disk (key = hash of the queries),
    so repeated runs do not call the API again.
    """
    # I hash the queries to create short fingerprints to not reuse a stale cache by mistake
    key = hashlib.md5("\n".join(queries).encode()).hexdigest()[:10]
    f = target_dir / f"emb_cache_{tag}_{key}.npy"
    # Here I load the saved embeddings for a rerun
    if f.exists():
        return np.load(f)

    # When there isnt a embedding in the cache I call the embedding API and convert the result into a numpy array
    emb = np.asarray(embed(queries))
    # Next I safe the embedding for the next run
    np.save(f, emb)
    return emb


def rrf(*rankings, k=60):
    """
    This function computes the Reciprocal Rank Fusion
    Each document gets 1/(k + rank) per ranking
    (top 100 of each ranking only). Ties keep first-seen order, i.e. the order
    of the arguments (BM25 before embeddings), same as in search_nomenclature.
    """
    s = {}
    for r in rankings:
        for pos, i in enumerate(r[:100].tolist()):
            s[i] = s.get(i, 0) + 1 / (k + pos + 1)
    # fromiter builds a numpy int32 array from the sorted document ids without needing to make a temporary list first
    return np.fromiter(sorted(s, key=s.get, reverse=True), dtype=np.int32)


def metrics(ranked, sel):
    """
    This function defines what metrics are computed to define which tokenizer method (or embedding) works best.

    ranked[i]: document indices for dev item i, best first.
    sel: dev items to evaluate. Gold is the correct HS-6 of that item.
    R@k     = share of items whose gold code is within the top k
    HS4_R@8 = share with a code of the right 4-digit heading in the top 8
    MRR     = mean of 1/rank of the gold code (0 if not retrieved)"""
    # 1-based rank of the gold code, if not retrieved we default to inf
    first = np.full(len(sel), np.inf)      
    # Heading hit flag per item
    head = np.zeros(len(sel), dtype=bool)
    for j, i in enumerate(sel):
        # document order for this query
        r = ranked[i]
        hit = np.flatnonzero(code_cat[r] == gold_cat[i])
        # if the gold code was retrieved, we add one
        if hit.size:
            first[j] = hit[0] + 1
        # The right heading is in top 8
        head[j] = (hs4_cat[r[:8]] == gold4_cat[i]).any()
    return {"n": len(sel),
            "R@1": (first == 1).mean(),
            "R@8": (first <= 8).mean(),
            "R@20": (first <= 20).mean(),
            "HS4_R@8": head.mean(),
            # average inverse rank, misses score 0
            "MRR": (1 / first).mean()}        

# The positions of all dev items, which is used to evaluate on the full dev set
all_items = np.arange(len(gold))
# The position of all items where all plants agree on the common label, used for the clean_label subset
agree_items = np.flatnonzero(full_agree)


def add_rows(rows, qset, variant, mode, ranked):
    """
    This function computes the metrics on all dev items and on the subset where all plants agree.
    """
    for subset, sel in (("all", all_items), ("agree=1", agree_items)):
        rows.append({"query": qset, "variant": variant, "mode": mode, "subset": subset,
                     **metrics(ranked, sel)})


##### Finally the evaluation is done

rows, emb_rank = [], {}

# Embedding ranking: once per query set, independent of the tokenizer
for qset, queries in query_sets.items():
    # query vectors from cache or API call
    q_emb = cached_embed(queries, qset)
    # similarity of every query to every subheading, then sorted to best first
    emb_rank[qset] = np.argsort(-(q_emb @ sub["emb"].T), axis=1, kind="stable").astype(np.int32)
    # score embeddings alone, no tokenizer
    add_rows(rows, qset, "-", "emb", emb_rank[qset])

# BM25 and hybrid: the index is built once per variant and reused for both query sets
for name, tok in VARIANTS.items():
    # To see if my class paid off, i time this variant
    start = time.time()
    # I tokenize the subheading texts and build a BM25 index
    bm25 = SparseBM25().fit(tok(docs))
    for qset, queries in query_sets.items():
        # I do a keyword ranking with the same tokenizer 
        bm_rank = bm25.rank(tok(queries))
        # I fuse keyword and embedding rankings per query (RFF)
        hy_rank = [rrf(b, e) for b, e in zip(bm_rank, emb_rank[qset])]
        # Here I score BM25 alone
        add_rows(rows, qset, name, "bm25", bm_rank)
        # And here the fused ranking
        add_rows(rows, qset, name, "hybrid", hy_rank)
    print(f"{name}: {time.time() - start:.1f}s, vocabulary {len(bm25.vec.vocabulary_)}")

# I put all metrics in one table
res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
# And i keep the full table on disk
res.to_csv(target_dir / "tokenizer_results.csv", index=False)

# Decision view: hybrid, query set B, all items, best R@8 first
# I keep only the rows that the decision rule uses
view = res[(res["query"] == "B") & (res["mode"] == "hybrid") & (res["subset"] == "all")]
print("\nDecision view (hybrid, query B, subset all):")
print(view.sort_values("R@8", ascending=False)[["variant", "R@1", "R@8", "R@20", "HS4_R@8", "MRR"]]
      .to_string(index=False))

# Also save the exact queries used, so the result can be traced and reproduced
dev_set[["Material ID", "label", "agreement", "query_A", "query_B"]].to_csv(target_dir / "tokenizer_queries.csv", index=False)

# Decision rule (fixed in advance): highest hybrid R@8 on query set B, subset "all".
# If two variants differ by < ~3 points, take the simpler one (order T0 -> T9).
# Check that the ranking is the same on subset "agree=1".
# With 10 variants the winner on the dev set is slightly optimistic, thus I confirm the
# chosen variant against the baseline T2 on a held-out set before rebuilding the index.

