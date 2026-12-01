"""
This script gives the results for the quantitative analysis:
-   accuracy at chapter/heading/HS-6, top1 and top3, invalid-code rate
-   bootstrap confidence intervals, McNeymar tests between systems with Holm correction
-   mean +- std over repeated runs
-   calibration: ECE, brier score, reliability bins, raw vs platt-scaled
-   selective accuracy/risk coverage for deferral
-   cost and latency per material, accuracy per number of agent steps
-   disagreement matrix: system vs sap consensus vs expert
"""

#####IMPORTS
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
############

####### Check correctness per material

def add_correctness(df: pd.DataFrame, valid_hs6: set) -> pd.DataFrame:
    """
    this function adds a boolean column per criterion, for every row (run x material)
    -   correct_ch, correct_hd, correct: top1 matches the label at 2/4/6 digits
    -   correct_top3: correct code in top3
    -   correct_accepted: top1 is one of codes expert accepted
    -   invalid: not in '22 nomenclature
    -   no_decision
    """
    df = df.copy()

    # missing values are replaces by strings, counts as not correct
    t, l = df["top1"].fillna(""), df["label"].fillna("#")

    df["no_decision"] = df["top1"].isna()

    # compare the 2,4,6 digits 
    df["correct_ch"] = t.str[:2] == l.str[:2]
    df["correct_hd"] = t.str[:4] == l.str[:4]
    df["correct"] = t == l

    # top3 correct
    df["correct_top3"] = [lab in codes for lab, codes in zip(df["label"], df["top3"])]

    # lenient top1
    accepted = df["accepted"] if "accepted" in df else df["label"].map(lambda x: [x])
    df["correct_accepted"] = [top in (acc or []) for top, acc in zip(df["top1"], accepted)]

    # invalid codes
    df["invalid"] = df["top1"].notna() & ~df["top1"].isin(valid_hs6)

    return df

#### Now the accuracy with CI and repeated runs

metrics = ["correct_ch", "correct_hd", "correct", "correct_top3", "correct_accepted", "invalid", "no_decision", "defer", "forced"]

def bootstrap_ci(values, n_boot: int = 2000, seed: int=0, alpha: float = 0.05) -> tuple[float, float]:
    """
    This function computes a 95% bootstrap CI of a mean.
    This means it resamples the materials with replacements many times and takes the 2.5th 97.5th percentile of the resampled means
    and this shows how the accuracy could diverge with a different sample of materials
    """

    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (np.nan, np.nan)

    rng = np.random.default_rng(seed)
    # n_boot samples of the same size as the data, drawn with replacement, mean of each sample
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))

def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    This function creates one row per system with the mean over repeated runs, the std across repetitions
    and a bootstrap CI for hs6 top1 accuracy
    """
    per_run = df.groupby(["system", "run_id"])[metrics].mean().reset_index()
    # mean and std over the runs of each sys
    mean = per_run.groupby("system")[metrics].mean()
    # NaN if only one run
    sd = per_run.groupby("system")[metrics].std(ddof=1).add_suffix("_sd")
    n_reps = per_run.groupby("system").size().rename("n_reps")
    n_units = df[df["rep"] == 0].groupby("system").size().rename("n_units")

    # The bootstrap CI on first rep, which describes the sampling uncertainty over materials
    ci = {s:bootstrap_ci(g["correct"]) for s, g in df[df["rep"] == 0].groupby("system")}
    ci = pd.DataFrame(ci, index=["correct_ci_low", "correct_ci_high"]).T

    out = pd.concat([n_units, n_reps, mean, sd[["correct_sd", "correct_top3_sd"]], ci], axis=1)
    return out.sort_values("correct", ascending=False).round(4)


##### Now I define the paired significance tests between the different systems

def mcnemar_exact(a, b) -> tuple[int, int, float]:
    """
    McNeymar test for two systems on the same materials.
    Under H0 both are equally good, and then we do a binomial test
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    # a correct, b wrong
    n10 = int(np.sum(a & ~b))
    # a wrong, b correct
    n01 = int(np.sum(~a & b))
    # No discordant materials so the systems cannot be told apart
    p = 1.0 if n10 + n01 == 0 else binomtest(n10, n10 + n01, 0.5).pvalue
    return n10, n01, float(p)

def holm(pvals:list[float]) -> list[float]:
    """
    holm correction for multiple comparisons, since there are multiple systems
    = i multiply the i'th smallest by (m - i), and keep the adjusted values monotone.
    It controls the chance of any false positive across all tests
    """
    p = np.asarray(pvals, float)
    # smallest p first
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        # the smallest p is multiplied by m, the next by m - 1...capped at 1
        # max() keeps the adjusted values from decreasing
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()

def paired_permutation(a, b, n_perm: int = 20000, seed: int = 0) -> float:
    """
    Paired sign-flip permutation test on per-material scores (here: accuracy averaged over the repetitions, so 0, 1/3, 2/3, 1).
    Under H0 both systems are exchangeable on each material, so the sign of each material's difference is random.
    The p-value is the share of random sign flips with a mean difference at least as large as the observed one (two-sided).
    """
    d = np.asarray(b, float) - np.asarray(a, float)
    # materials where both systems score equally don't carry information
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    # +1 so that the p-value is never exactly 0
    return float((np.sum(perm >= observed - 1e-12) + 1) / (n_perm + 1))

def compare_systems(df: pd.DataFrame, pairs: list[tuple[str, str]], metric:str = "correct") -> pd.DataFrame:
    """
    This function does a paired comparison for each pair of systems, aligned on the materials both systems processed.
    -   main test (p, p_holm): paired permutation test on each material's accuracy averaged over ALL repetitions of a system.
        Each material counts exactly once, whatever the number of repetitions, so the n is the number of materials.
    -   secondary test (p_mcnemar_rep0): exact McNemar on the first repetition only, as a check with a single run per system.
    Holm-adjusted over all comparisons of the call. The paired bootstrap CI is for the difference acc_b - acc_a.
    """
    # per material: mean over the repetitions of each system
    per_unit = df.groupby(["system", "unit_id"])[metric].mean()
    n_reps = df.groupby("system")["run_id"].nunique()
    rep0 = df[df["rep"] == 0]
    rows = []
    for a, b in pairs:
        if a not in per_unit.index.get_level_values(0) or b not in per_unit.index.get_level_values(0):
            continue
        # i put both systems' results for the same materials side by side
        m = pd.concat([per_unit[a].rename("a"), per_unit[b].rename("b")], axis=1, join="inner")
        if m.empty:
            continue
        diff = (m["b"] - m["a"]).to_numpy()
        lo, hi = bootstrap_ci(diff)

        # McNemar on the first repetition (one row per material per system)
        m0 = (rep0[rep0["system"] == a][["unit_id", metric]].merge(rep0[rep0["system"] == b][["unit_id", metric]], on="unit_id", suffixes=("_a", "_b")))
        n10, n01, p_mc = mcnemar_exact(m0[f"{metric}_a"], m0[f"{metric}_b"])

        rows.append({"system_a": a, "system_b": b, "n": len(m), "reps_a": int(n_reps[a]), "reps_b": int(n_reps[b]),
                     "acc_a": m["a"].mean(), "acc_b": m["b"].mean(), "diff": diff.mean(), "diff_ci_low": lo, "diff_ci_high": hi,
                     "p": paired_permutation(m["a"], m["b"]),
                     "only_a_correct_rep0": n10, "only_b_correct_rep0": n01, "p_mcnemar_rep0": p_mc})

    out = pd.DataFrame(rows)
    if not out.empty:
        # for testing many pairs at once
        out["p_holm"] = holm(out["p"].tolist())
        out["significant"] = out["p_holm"] < 0.05
        out["p_mcnemar_rep0_holm"] = holm(out["p_mcnemar_rep0"].tolist())
    return out.round(4)



#### calibration

def reliability_bins(conf, correct, n_bins:int = 10):
    """
    This function groups materials into equal-width confidence bins and compares per bin the mean
    confidence with the actual accuracy. If they are well calibrated the both are equal.
    This is needed for the reliability diagram and the ECE
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    # bin number per material, 1.0 confidence goes to the last bin
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = [{
        "bin": b,
        "n": int((bins == b).sum()),
        "mean_conf": conf[bins == b].mean() if (bins == b).any() else np.nan,
        "accuracy": correct[bins == b].mean() if (bins == b).any() else np.nan
    } for b in range (n_bins)]
    return pd.DataFrame(rows)

def ece(conf, correct, n_bins: int = 10) -> float:
    """
    This function computes the expected calibration error, so the gap between confidence and accuracy per bin 
    and weighted by how many materials are in the bin. 0 = perfectly calibrated
    """
    # drop na to ignore empty bins
    rb = reliability_bins(conf, correct, n_bins).dropna() 
    return float((rb["n"] * (rb["mean_conf"] - rb["accuracy"]).abs()).sum() / rb["n"].sum())

def brier(conf, correct) -> float:
    """
    This function computes the brier score, which is the mean squared differences between confidence
    and outcome (1 is correct, 0 is wrong). A score of zero is perfect. It rewards being right, but also being honest about uncertainty
    """
    return float(np.mean((np.asarray(conf, float) - np.asarray(correct, float))** 2))

def platt_crossfit(conf, correct, folds: int = 5, seed: int = 0) -> np.ndarray:
    """
    Platt scaling, cross-fitted, which is a logistic regression that maps the raw confidence
    to a calibrated one. Each material is recalibrated by a model fitted on the other folds, 
    so the calibration is never evaluated on the data it was fitted on.
    """
    # I clip away 0 and 1 and then transform it to log-odds so that logistic regression works on the scale
    c = np.clip(np.asarray(conf, float), 1e-4, 1 - 1e-4)
    x = np.log(c / (1 - c))
    y = np.asarray(correct, int)
    out = np.full(len(y), np.nan)

    # the fitting needs both outcomes, and enough of each for every fold, otherwise i keep the raw values
    if len(set(y)) < 2 or min(np.bincount(y)) < folds:
        return np.asarray(conf, float)

    # here it is stratified, so every fold has about the same share of correct decisions
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        # fitted on other folds
        lr = LogisticRegression().fit(x[train, None], y[train])
        # applied on this fold
        out[test] = lr.predict_proba(x[test, None])[:, 1]
    return out

def calibration_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    This function uses the previous functions to compute the ECE and Brier per sys, raw and platt-scaled
    """
    rows = []
    for s, g in df[(df["rep"] == 0) & df["top1_conf"].notna()].groupby("system"):
        cal = platt_crossfit(g["top1_conf"], g["correct"])
        rows.append({"system": s, "n": len(g),
                     "accuracy": g["correct"].mean(),
                     "mean_conf": g["top1_conf"].mean(),
                     "ece_raw": ece(g["top1_conf"], g["correct"]),
                     "brier_raw": brier(g["top1_conf"], g["correct"]),
                     "ece_platt": ece(cal, g["correct"]),
                     "brier_platt": brier(cal, g["correct"]) 
                     
                     })
    return pd.DataFrame(rows).set_index("system").round(4)

### Check deferal, risk coverage

def risk_coverage(conf, correct) -> pd.DataFrame:
    """
    This function sorts materials by confidence and decides only the top share.
    For every coverage level, accuracy of the chosen materials is computed (selective accuracy)
    and the confidence threshold that produces the coverage
    """
    order = np.argsort(-np.asarray(conf, float))
    c = np.asarray(correct, float)[order]
    # num of materials decided automatically
    n = np.arange(1, len(c) + 1)
    return pd.DataFrame(
        {
            "coverage": n / len(c),
            "selective_accuracy": np.cumsum(c) / n,
            "threshold": np.asarray(conf, float)[order]
        }
    )

def deferral_table(df: pd.DataFrame, target_accuracy: float = 0.95) -> pd.DataFrame:
    """
    For each system the aurc is calculated (area under the risk-coverage curve), which is the mean 
    error over all coverage level, the lower the better.
    It also calculates the coverage_at_95 / threshold_at_95, which is how many materials can be decided automatically at >=95%
    accuracy and the confidence threshold for it.
    Finally, it calculates the self_defer_rate / accuracy_(not_)deferred, which is how useful the model's own defer flag is.
    """

    rows = []

    for s, g in df[(df["rep"] == 0) & df["top1_conf"].notna()].groupby("system"):
        rc = risk_coverage(g["top1_conf"], g["correct"])
        # I check the coverage levels that reach the target
        good = rc[rc["selective_accuracy"] >= target_accuracy]
        # and the materials the model did not defer
        kept = g[~g["defer"]]
        rows.append(
            {
                "system": s,
                "aurc": float(np.mean(1 - rc["selective_accuracy"])),
                f"coverage_at_{int(target_accuracy * 100)}": float(good["coverage"].max()) if len(good) else 0.0,
                f"threshold_at_{int(target_accuracy * 100)}": float(good.iloc[-1]["threshold"]) if len(good) else np.nan,
                "self_defer_rate": g["defer"].mean(),
                "accuracy_not_deferred": kept["correct"].mean() if len(kept) else np.nan,
                # if the defer flag works, deferred materials should be much less accurate
                "accuracy_deferred": g[g["defer"]]["correct"].mean() if g["defer"].any() else np.nan
            }
        )
    return pd.DataFrame(rows).set_index("system").round(4)

#### Now functions to compute the cost, latency and agent steps

def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the mean cost, latency and tokens per material, per system overall repetitions and 
    the cost per correct decision (cost / accuracy) to compare systems at their value.
    """

    cols = ["cost_usd", "latency_s", "prompt_tokens", "completion_tokens", "reasoning_tokens", "n_steps"]
    out = df.groupby("system")[cols].mean()
    acc = df.groupby("system")["correct"].mean()
    # I avoid a ZeroDivision error and divide by nan
    out["cost_per_correct_usd"] = out["cost_usd"] / acc.replace(0, np.nan)
    return out.round(5)

def accuracy_by_step(df: pd.DataFrame) -> pd.DataFrame:
    """
    for the agent this function looks at the accuracy and number of materials by number of steps used,
    plus the share of of forced finishes. this shows whether more iterations help, or if long runs are hard cases
    """
    a = df[df["mode"] == "agent"]
    if a.empty:
        return pd.DataFrame()
    return (a.groupby(["system", "n_steps"]).agg(n=("correct", "size"), accuracy=("correct", "mean"), forced=("forced", "mean")).reset_index().round(4))

#### Now I look at the disagreement between system vs SAP consensus vs expert gold set

def disagreement_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    This function computes per system how often system, SAP consensus and expert agree:
    -   corrects_sap: system = expert, consensus != expert
    -   breaks_sap system != expert, consensus = expert
    """
    g = df[(df["rep"] == 0) & (df["split"] == "gold")]
    rows = []

    for s, x in g.groupby("system"):
        # here the system agrees with the expert
        sys_exp = x["top1"] == x["label"]
        # consensus = expert
        con_exp = x["consensus"] == x["label"]
        # system = consensus
        sys_con = x["top1"] == x["consensus"]
        rows.append({
            "system": s,
            "n": len(x),
            "system=expert":sys_exp.mean(),
            "consensus=expert": con_exp.mean(),
            "system=consensus": sys_con.mean(),
            "all_three_agree": (sys_exp & con_exp).mean(),
            "corrects_sap": (sys_exp & ~con_exp).mean(),
            "breaks_sap": (~sys_exp & con_exp).mean(),
            "all_differ": (~sys_exp & ~con_exp & ~sys_con).mean()
        })
    return pd.DataFrame(rows).set_index("system").round(4)

def plant_vs_expert(df: pd.DataFrame) -> pd.DataFrame:
    """
    This function computes how often the SAP code agrees with the expert (HS6) per plant on the gold set
    A report for the SAP data quality itself and is independent of any system
    """
    # one row per material 
    g = df[(df["split"] == "gold")].drop_duplicates("unit_id")
    rows = []
    for _, r in g.iterrows():
        for plant, code in (r["plant_codes"] or {}).items():
            rows.append({"plant": plant, "agrees": code == r["label"]})
    p = pd.DataFrame(rows)
    return p.groupby("plant")["agrees"].agg(n="size", agreement="mean").round(4) if len(p) else p


## Here i see if the agent reproduces SAP codes and check if where all plants agree is where the model agrees more with it
def reproduction_by_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uses the silver splot to see how often the system reproduces the SAP consensus, seperately fir materials
    where all plants agree (agreement = 1) and where they disagree (agreement < 1)
    """
    x = df[df["rep"] == 0].copy()
    x["plants"] = x["agreement"].map(lambda a: "all agree" if a == 1 else "disagree")
    return (x.groupby(["system", "plants"])["correct"].agg(n="size", reproduces_sap="mean").round(4).reset_index())