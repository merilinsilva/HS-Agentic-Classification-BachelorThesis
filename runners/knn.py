"""
This script runs the baseline knn on a split and logs the run equally as the pipeline and agent do.

It compares the results of the knn model if it is run over:
    1. The company SAP history (grouped exclusion), Question: Is the LLM even needed?
    2. The Nomenclatures, no company codes
    3. The most frequent code in the reference set -> which is the baseline that each system should beat.
"""

#####IMPORTS
import argparse
import sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from harness.sap_loader import load_all, subsample, dedupe_materials
from harness.serialize import serialize
from tools.precedents import PrecedentIndex, embed_cached
from tools.nomenclature import load_index
from llm.run_logger import RunLogger
############

def reference_set(sets: dict) -> pd.DataFrame:
    """
    This function defines the reference set, so all the silver materials (dev and test), labelled with the plant majority.
    The gold set is never used for the reference but for evaluation.
    Duplicate rows are dropped so that no material gets a double vote.
    """

    return dedupe_materials(pd.concat([sets["dev"], sets["test"]], ignore_index=True), "reference")


def nomenclature_top3(query_vecs: np.ndarray) -> list[list[tuple[str, float]]]:
    """
    This function computes the kNN over the nomenclature: the 3 HS '22 subheadings whose text is most similar to the material.
    The confidence is the softmax over the top3 similarities, since this baseline has no real probability
    """
    # Load the subheadings from the '22 nomenclature
    subheading = load_index()["subheading"]
    codes = subheading["df"]["HS6"].astype(str).str.zfill(6).to_numpy()
    similarities = query_vecs @ subheading["emb"].T
    out = []

    for row in similarities:
        top = np.argsort(-row)[:3]
        # Here I compute the numerically stabilized unnormalized exponentials, which is the numerator step of a temperature-scaled softmax 
        weight = np.exp((row[top] - row[top].max()) * 20)
        out.append([(codes[i], float(p)) for i, p in zip(top, weight / weight.sum())])
    return out


def run(split: str, condition:str, method:str, k:int = 10, n: int | None = None, sample: int | None = None):
    """
    This function runs the steps to do KNN over a set under a specific condition and one of the 3 methods defined
    at the top of this script
    """ 
    sets = load_all()
    # Only look at the first n materials if n is giveb
    df = sets[split].head(n) if n else sets[split]
    # or a stratified random sample of the split
    if sample:
        df = subsample(df, sample)
    reference = reference_set(sets)

    # Here I embed all query materials in one batch and cach. This being the same text that the LLM sees
    query_vecs = embed_cached([serialize(r, condition) for _, r in df.iterrows()], condition)
    
    # Historical SAP data
    if method == "knn":
        index = PrecedentIndex(reference, condition)
        preds = [index.predict(v, mid, k=k) for v,mid in zip(query_vecs, df["Material ID"])]
    # '22 Nomenclature
    elif method == "nomenclature":
        preds = nomenclature_top3(query_vecs)
    # majority codes
    else:
        counts = Counter(reference["label"])
        total = sum(counts.values())
        top3 = [(c, count / total) for c, count in counts.most_common(3)]
        preds = [top3] * len(df)

    # Here I log the run
    with RunLogger(mode="baseline", model=method, condition=condition, split=split, prompt_hash="none", k=k, reference_size=len(reference), n_units=len(df), sample=sample) as log:
        for (_, row), top3 in zip(df.iterrows(), preds):
            log.prediction(row["Material ID"], top3, label=row["label"])
        print("run saves as", log.run_id)

    # Here, I quickly check the top1 and top3 accuracy, yet fukl evaluation is done separately
    labels = df["label"].tolist()
    top1 = np.mean([bool(p) and p[0][0] == l for p, l in zip(preds,labels)])
    top3 = np.mean([l in [c for c, _ in p] for p,l in zip(preds, labels)])
    print(f"{method} | {split} | condition {condition}: top1 {top1:.1%}, top3 {top3:.1%} | (n={len(df)})")

# Here the argument parser is computed to later run the script
# python3 -m runners.knn --split gold --condition B --method knn
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["dev", "test", "gold"])
    p.add_argument("--condition", default="A", choices=["A", "B", "C"])
    p.add_argument("--method", default="knn", choices=["knn", "nomenclature", "majority"])
    p.add_argument("--k", type=int, default=10, help="number of neighbours (knn)")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--sample", type=int, default=None, help="Stratified random sample of about n materials (seed 42)")
    a = p.parse_args()
    run(a.split, a.condition, a.method, k=a.k, n=a.n, sample=a.sample)