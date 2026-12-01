"""
This script carries out precedent search, where it is checked how similar materials were coded.
It is utilized for the knn baseline, where there is no LLM and for the agent as the tool similar_materials.

The materials are embedded from the equal serialized text that the LLM works with, so the same as the index. 
Additionally, there is grouped exclusion used to make sure that near-identical materials aren't referenced in the query as the group, so that it doesn't merely prove memorization skills.
"""

######IMPORTS
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
import sys
import threading

import numpy as np
import pandas as pd

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
# Prepares the material information for the currently analyzed condition (A,B,C)
from harness.serialize import serialize
# mask removes any similar formatted HS-codes in the analyzed material text
from harness.masking import mask
# embed uses the embedding model text-embedding-3-small from the Azure foundry to embed the material information
from tools.embeddings import embed
#############

# Here I define the paths needed
# btw Path is a object oriented class that represents filesystem paths across operating systems, so it removes plattform native path differences: https://docs.python.org/3/library/pathlib.html
base_dir = Path(__file__).resolve().parent.parent 
# Where I cached embedding vectors of the material texts get saved. 
cache_dir = base_dir / "data/cache/knn"
# If the folder for the cache doesnt exist (exist_ok set to true so no FileExistsError is raised),it is created
cache_dir.mkdir(parents=True, exist_ok=True)

def group_of(material_id: str) -> str:
    """
    To make the group exclusion possible, this function extracts the material group, by looking at the ID prefix
    If the part before the first dot is too short, it looks at the second segment.
    """
    parts = str(material_id).split(".")
    return parts[0] if len(parts[0]) >= 3 else ".".join(parts[:2])

_cache_lock = threading.Lock()

def embed_cached(texts: list[str], condition: str) -> np.ndarray:
    """
    This function embeds material information or reuses vectors that already exist.
    Cache is keyed by the hash so that if serialze() changes, new texts are embedded again.
    """
    # Handles the case that two threads are working on the embedding file
    with _cache_lock:
        path = cache_dir / f"emb_{condition}.pkl"
        cache = pickle.load(open(path, "rb")) if path.exists() else {}
        # Here, i hash the material information
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        # Not yet hashed materials
        missing = [(k, t) for k, t in zip(keys, texts) if k not in cache]

        if missing:
            # we ignore the keys
            vectors = embed([t for _,t in missing])
            # now we save the keys and embedded materials
            cache.update({k: v for (k, _), v in zip(missing, vectors)})
            pickle.dump(cache, open(path, "wb"))

        # I return vertically stacked arrays of the material text vectors
        return np.vstack([cache[k] for k in keys])

class PrecedentIndex:
    """
    This class bundles data that is expensive to build once with the operations that works on it and several such indexes must coexist.
    To build an index, one must serialize and embed ca. 500 reference materials and then functions are called for each material per tool call. 
    So the class keeps embeddings, labels, groups, and descriptions together in memory, so that everything is built once per run and not once per call
    """

    def __init__(self, reference:pd.DataFrame, condition:str):
        # I turn everything into numpy arrays so that i can later compute the cosine similarity
        self.condition = condition
        self.ids = reference["Material ID"].astype(str).to_numpy()
        self.groups = np.array([group_of(i) for i in self.ids])
        self.labels = reference["label"].to_numpy() # silver labels
        self.descriptions = reference["Material"].fillna("").astype(str).to_numpy()
        self.emb = embed_cached([serialize(r, condition) for _, r in reference.iterrows()], condition)
    
    def neighbours(self, query_vec: np.ndarray, exclude_group:str, k:int) -> list[tuple[int, float]]:
        """
        This function returns the k most similar reference materials as (row index, cosine similarity)
        and exludes every material from the query's own group
        """
        similarities = self.emb @ query_vec
        # any in-group members get the similarity score minus infinity so they aren't regarded
        similarities[self.groups == exclude_group] = -np.inf
        # Here, I return the indices of the top k highest values in similarities, which are sorted in descending order (minus sign)
        top = np.argsort(-similarities)[:k]
        # I ignore inf and nan values
        return [(int(i), float(similarities[i])) for i in top if np.isfinite(similarities[i])]

    def vote(self, neighbours: list[tuple[int, float]]) -> list[tuple[str, float]]:
        """
        Here the neighbours are transformed into topk predictions. Each neighbour votes for its code, weighted by its similarity.
        The confidence is the share of total vote so that all the shares sum up to 1 and contain the same meaning as the LLM's confidence
        """
        # Any missing key is initialized with 0.0 and no KeyError is raised to accumulate the scores from the neighbours
        scores = defaultdict(float)
        # with the dict, i dont need to check if it is in the dict already and can just add the similarity scores
        for i, similarity in neighbours:
            scores[self.labels[i]] += max(similarity, 0.0)

        total = sum(scores.values())
        if total == 0:
            return []
        # I sort by the values (scores)descendingly and take the top 3
        ranked = sorted(scores.items(), key=lambda x:x[1], reverse=True)[:3]
        # Top 3 codes + confidence scores
        return [(code, score / total) for code, score in ranked]



    def predict(self, query_vec: np.ndarray, material_id:str, k:int = 10) -> list[tuple[str, float]]:
        """
        This is the knn baseline for one material, so ther top3 (default=3) codes and their confidence score
        """
        return self.vote(self.neighbours(query_vec, group_of(material_id), k))

    def tool_result(self, row, k:int = 5) -> str:
        """
        This is the agent tool similar_material: it takes the k most similar coded materials as a JSON
        """
        query_vec = embed_cached([serialize(row, self.condition)], self.condition)[0]
        nbrs = self.neighbours(query_vec, group_of(row["Material ID"]), k)

        return json.dumps(
            {
                "note": ("Codes as currently used in SAP. They are precedents, not verified decisions, which could be wrong"),
                "similar_materials": [{"description": mask(self.descriptions[i]), "code": f"{self.labels[i]}", "similarity": round(sim, 3)} for i, sim in nbrs],
            }, ensure_ascii=False
        )