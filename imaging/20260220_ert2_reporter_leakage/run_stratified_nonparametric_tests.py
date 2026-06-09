from itertools import combinations
import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "per_fov_leakage_raw.csv"
LINKER_ORDER = ["D3", "GS", "GC", "GFP"]
DOX_ORDER = ["-dox", "+dox"]


def _gser(a, x):
    eps = 3e-14
    gln = math.lgamma(a)
    if x <= 0:
        return 0.0
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(200):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * eps:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gcf(a, x):
    eps = 3e-14
    fpmin = 1e-300
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 201):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def gammaincc(a, x):
    if x < a + 1.0:
        return 1.0 - _gser(a, x)
    return _gcf(a, x)


def chi2_sf(x, df):
    return gammaincc(df / 2.0, x / 2.0)


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def kruskal_wallis(groups):
    groups = [np.asarray(g, dtype=float) for g in groups if len(g) > 0]
    ns = np.array([len(g) for g in groups], dtype=float)
    all_vals = np.concatenate(groups)
    ranks = rankdata(all_vals)
    n_total = len(all_vals)
    rank_sums = []
    start = 0
    for n in ns.astype(int):
        rank_sums.append(ranks[start : start + n].sum())
        start += n
    rank_sums = np.array(rank_sums)
    h = (12.0 / (n_total * (n_total + 1.0))) * np.sum(
        (rank_sums**2) / ns
    ) - 3.0 * (n_total + 1.0)
    _, counts = np.unique(all_vals, return_counts=True)
    tie_term = np.sum(counts**3 - counts)
    correction = 1.0 - tie_term / (n_total**3 - n_total)
    h_corrected = h / correction if correction > 0 else h
    df = len(groups) - 1
    return float(h_corrected), int(df), float(chi2_sf(h_corrected, df))


def mann_whitney_exact_two_sided(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    ranks = rankdata(np.concatenate([x, y]))
    u_obs = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    max_u = n1 * n2
    total = math.comb(n1 + n2, n1)
    rank_sum_base = n1 * (n1 + 1) / 2.0
    u_values = []
    for combo in combinations(range(n1 + n2), n1):
        u_values.append(ranks[list(combo)].sum() - rank_sum_base)
    u_values = np.asarray(u_values)
    lower = min(u_obs, max_u - u_obs)
    upper = max(u_obs, max_u - u_obs)
    p_value = np.count_nonzero(
        (u_values <= lower + 1e-12) | (u_values >= upper - 1e-12)
    ) / total
    return float(u_obs), min(float(p_value), 1.0)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def sig_label(p_value):
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def main():
    fov = pd.read_csv(DATA_PATH)
    fov = fov[fov["Exclude_QC"].astype(str).str.lower().eq("false")].copy()
    fov["Leakage_Fraction"] = pd.to_numeric(
        fov["Leakage_Fraction"], errors="coerce"
    )
    fov = fov.dropna(subset=["Leakage_Fraction", "Linker", "Dox_Group"])
    fov = fov[
        fov["Linker"].isin(LINKER_ORDER) & fov["Dox_Group"].isin(DOX_ORDER)
    ].copy()

    summary = (
        fov.groupby(["Dox_Group", "Linker"], observed=True)["Leakage_Fraction"]
        .agg(
            N="count",
            Median="median",
            Mean="mean",
            SD="std",
            IQR=lambda x: np.percentile(x, 75) - np.percentile(x, 25),
        )
        .reset_index()
    )

    kw_rows = []
    pairwise_rows = []
    for dox in DOX_ORDER:
        groups = [
            fov[fov["Dox_Group"].eq(dox) & fov["Linker"].eq(linker)][
                "Leakage_Fraction"
            ].to_numpy()
            for linker in LINKER_ORDER
        ]
        h_value, df, p_value = kruskal_wallis(groups)
        kw_rows.append(
            {
                "Analysis": f"Linker comparison within {dox}",
                "Dox_Group": dox,
                "H": h_value,
                "df": df,
                "p_value": p_value,
                "Significance": sig_label(p_value),
            }
        )

        local_rows = []
        for linker_a, linker_b in combinations(LINKER_ORDER, 2):
            x = fov[
                fov["Dox_Group"].eq(dox) & fov["Linker"].eq(linker_a)
            ]["Leakage_Fraction"].to_numpy()
            y = fov[
                fov["Dox_Group"].eq(dox) & fov["Linker"].eq(linker_b)
            ]["Leakage_Fraction"].to_numpy()
            u_value, p_raw = mann_whitney_exact_two_sided(x, y)
            local_rows.append(
                {
                    "Dox_Group": dox,
                    "Comparison": f"{linker_a} vs {linker_b}",
                    "Linker_A": linker_a,
                    "Linker_B": linker_b,
                    "Median_A": np.median(x),
                    "Median_B": np.median(y),
                    "U": u_value,
                    "p_raw": p_raw,
                }
            )
        local = pd.DataFrame(local_rows)
        local["p_holm_within_family"] = holm_adjust(local["p_raw"].to_numpy())
        local["Significance_Holm"] = local["p_holm_within_family"].map(sig_label)
        pairwise_rows.extend(local.to_dict("records"))

    dox_rows = []
    for linker in LINKER_ORDER:
        minus = fov[
            fov["Linker"].eq(linker) & fov["Dox_Group"].eq("-dox")
        ]["Leakage_Fraction"].to_numpy()
        plus = fov[
            fov["Linker"].eq(linker) & fov["Dox_Group"].eq("+dox")
        ]["Leakage_Fraction"].to_numpy()
        u_value, p_raw = mann_whitney_exact_two_sided(minus, plus)
        dox_rows.append(
            {
                "Linker": linker,
                "Comparison": "-dox vs +dox",
                "N_-dox": len(minus),
                "N_+dox": len(plus),
                "Median_-dox": np.median(minus),
                "Median_+dox": np.median(plus),
                "U": u_value,
                "p_raw": p_raw,
            }
        )

    kw = pd.DataFrame(kw_rows)
    pairwise = pd.DataFrame(pairwise_rows)
    dox_response = pd.DataFrame(dox_rows)
    dox_response["p_holm_across_linkers"] = holm_adjust(
        dox_response["p_raw"].to_numpy()
    )
    dox_response["Significance_Holm"] = dox_response[
        "p_holm_across_linkers"
    ].map(sig_label)

    kw.to_csv(BASE / "kruskal_wallis_linker_by_dox_no_outliers_removed.csv", index=False)
    pairwise.to_csv(
        BASE / "posthoc_linker_pairwise_by_dox_no_outliers_removed_holm.csv",
        index=False,
    )
    dox_response.to_csv(
        BASE / "within_linker_dox_response_no_outliers_removed_holm.csv",
        index=False,
    )
    summary.to_csv(
        BASE / "stratified_nonparametric_summary_no_outliers_removed.csv",
        index=False,
    )

    print("Kruskal-Wallis linker comparisons")
    print(kw.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPairwise linker comparisons within each dox group")
    print(pairwise.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nWithin-linker dox response")
    print(dox_response.to_string(index=False, float_format=lambda x: f"{x:.6g}"))


if __name__ == "__main__":
    main()
