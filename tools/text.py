# Shared tokenizer for BM25: used by build_index.py, search_nomenclature and test_tokenizer.py.
# Change it here only, and rebuild the index afterwards (the index stores which tokenizer built it).

import re
from functools import lru_cache

import nltk
import Stemmer
from nltk.corpus import stopwords

# Which tokenizer the index and the queries use. This is the only line to change.
#   "bpe_cl100k": tiktoken BPE (T9 in test_tokenizer.py). Best R@1 and MRR with hybrid search,
#                 most stable on the clean-label subset, same vocabulary as the OpenAI embeddings.
#   "snowball"  : regex + stop words + Snowball stemming (T2, the previous default).
TOKENIZER = "bpe_cl100k"

# I use the predefined stop-words list from nltk: https://gist.github.com/sebleier/554280
try:
    _nltk_stop = stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)
    _nltk_stop = stopwords.words("english")

# NLTK's list also contains words that carry meaning in HS nomenclature
# (negations, comparisons, quantities, "other" residual categories). Keep them.
_KEEP = {
    "not", "no", "nor", "other", "than", "more", "most", "less", "few",
    "over", "under", "above", "below", "up", "down", "off", "only",
    "both", "all", "any", "each", "same", "own", "between", "against",
}

_STOP = frozenset(w for w in _nltk_stop if w not in _KEEP)

_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:[.,]\d+)?")      # words and numbers, decimals kept


def _content_words(s: str) -> list[str]:
    """Lowercase, split into words and numbers, drop stop words."""
    return [t for t in _TOKEN_RE.findall(s.lower()) if t not in _STOP]


# --- Variant 1: Snowball stemming ---------------------------------------------
_stemmer = Stemmer.Stemmer("english")


def _snowball_many(texts: list[str]) -> list[list[str]]:
    return [_stemmer.stemWords(_content_words(t)) for t in texts]


# --- Variant 2: tiktoken BPE ---------------------------------------------------
@lru_cache(maxsize=None)
def _encoding():
    """Loaded on first use. tiktoken downloads the vocabulary file once and caches it
    (set the environment variable TIKTOKEN_CACHE_DIR to control where, e.g. in a Docker image)."""
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def _bpe_many(texts: list[str]) -> list[list[str]]:
    enc = _encoding()
    # Same cleaning as the other variant (lowercase, stop words out), then split into BPE pieces
    cleaned = [" ".join(_content_words(t)) for t in texts]
    out = []
    for ids in enc.encode_batch(cleaned):
        pieces = (enc.decode([i]).strip() for i in ids)    # BPE pieces carry a leading space
        out.append([p for p in pieces if p])
    return out


_VARIANTS = {
    "bpe_cl100k": (_bpe_many, "regex + NLTK stop words + tiktoken BPE cl100k_base"),
    "snowball": (_snowball_many, "regex + NLTK stop words + Snowball english"),
}
if TOKENIZER not in _VARIANTS:
    raise ValueError(f"Unknown TOKENIZER {TOKENIZER!r}, choose one of {list(_VARIANTS)}")

_tokenize_many, TOKENIZER_DESC = _VARIANTS[TOKENIZER]    # TOKENIZER_DESC is stored in the index metadata


def tokenize_many(texts: list[str]) -> list[list[str]]:
    """Tokenize many texts at once (faster for building the index)."""
    return _tokenize_many(texts)


def tokenize(s: str) -> list[str]:
    """Tokenize one text (used for queries). Same result as tokenize_many([s])[0]."""
    return _tokenize_many([s])[0]