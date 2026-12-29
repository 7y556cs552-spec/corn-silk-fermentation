# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.3.5",
#     "scipy==1.17.0",
#     "pandas==2.2.3",
#     "openpyxl==3.1.5",
#     "scikit-learn==1.8.0",
#     "threadpoolctl==3.6.0",
# ]
# ///

"""Corn silk fermentation analysis.

Place supplementary Tables S1–S5 (.xlsx) in the same folder as this script.
Run with verification: uv run corn_silk_analysis.py --verify
"""

import argparse
import re
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from string import ascii_lowercase

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import false_discovery_control, hypergeom, zscore
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
GROUPS = ["UCS", "SC", "LP", "CF_SC", "HI_SC", "LP_SC"]
SAMPLES = [f"{g}-{i}" for g in GROUPS for i in (1, 2, 3)]
QC = ["QC-1", "QC-2", "QC-3"]
TRAITS = ["pH", "T-AOC", "β-Glucosidase", "TFC", "TPC", "TTA", "Total carbohydrate"]
VOLATILES = [
    "3-Methyl-1-butanol", "2-Methyl-1-butanol", "Acetoin",
    "2-Pentanone", "Butanal", "Hexanal",
]
CONTRASTS = [
    ("LP", "UCS"), ("SC", "UCS"), ("SC", "LP"), ("CF_SC", "SC"),
    ("HI_SC", "SC"), ("LP_SC", "UCS"), ("CF_SC", "UCS"), ("HI_SC", "UCS"),
    ("HI_SC", "CF_SC"), ("LP_SC", "CF_SC"), ("LP_SC", "HI_SC"),
    ("CF_SC", "LP"), ("HI_SC", "LP"), ("LP_SC", "LP"),
]
PATHWAY_CONTRASTS = [
    "LP vs UCS", "CF_SC vs SC", "CF_SC vs LP", "HI_SC vs CF_SC",
    "LP_SC vs CF_SC", "LP_SC vs HI_SC",
]


def workbook(folder, number):
    pattern = rf"(?:^|[ _-])S{number}$"
    paths = [p for p in folder.glob("*.xlsx") if not p.name.startswith("~$")
             and re.search(pattern, p.stem, re.I)]
    if len(paths) != 1:
        raise ValueError(f"Expected one workbook ending in S{number}.xlsx in {folder}")
    return paths[0]


def read_table(folder, number, sheet=0):
    return pd.read_excel(workbook(folder, number), sheet_name=sheet,
                         keep_default_na=False, engine="openpyxl")


def trait_name(column):
    name = column.split(" (")[0]
    return "β-Glucosidase" if name == "Extracellular β-glucosidase activity" else name


def gc_ims(folder):
    assignments = read_table(folder, 4, "IS equivalents").set_index("Compound", verify_integrity=True)
    peaks = read_table(folder, 4, "Peak volumes").set_index("Peak No.", verify_integrity=True)
    standard = peaks.loc[peaks.Signal == "Internal standard"]
    if standard["Library assignment"].tolist() != ["4-Methyl-2-pentanol"]:
        raise ValueError("Expected one 4-methyl-2-pentanol internal standard in S4")
    volumes = peaks.loc[assignments["Peak No."], SAMPLES].astype(float)
    volumes.index = assignments.index
    # 0.5 mL of 2 mg/L standard per 1.0 g of sample, expressed in µg/kg.
    scale = 2.0 * 0.5 / 1.0 * 1000
    amounts = volumes.div(standard[SAMPLES].iloc[0].astype(float), axis=1) * scale
    return amounts, assignments["Class"]


def read_inputs(folder):
    with pd.ExcelFile(workbook(folder, 1), engine="openpyxl") as book:
        info = book.parse("Metabolite information", keep_default_na=False)
        matrix = book.parse("PQN-normalized peak areas", keep_default_na=False)
    info = info.set_index("Compound ID", verify_integrity=True)
    matrix = matrix.set_index("Compound ID", verify_integrity=True)
    selected = info["QC status"].eq("Passed")
    if len(info) != 1761 or selected.sum() != 1404 or info["Metabolite"].duplicated().any():
        raise ValueError("Unexpected metabolite count or duplicate names in S1")
    if set(matrix.index) != set(info.index[selected]):
        raise ValueError("S1 peak areas and QC flags disagree")
    check = info.loc[matrix.index, ["Metabolite index", "Metabolite"]]
    if not matrix[check.columns].equals(check):
        raise ValueError("S1 identifiers are inconsistent")
    cv = info["QC CV (fraction)"].astype(float)
    if not selected.equals(cv.le(0.30)):
        raise ValueError("Inconsistent CV threshold in S1")
    areas = matrix.set_index("Metabolite")[SAMPLES + QC].astype(float)
    cv_qc = areas[QC].std(axis=1) / areas[QC].mean(axis=1)
    np.testing.assert_allclose(cv_qc, cv.loc[matrix.index], rtol=1e-10, atol=1e-13)

    volatile, classes = gc_ims(folder)

    samples = read_table(folder, 5, "Biological replicates").set_index("Sample ID", verify_integrity=True)
    if set(samples.index) != set(SAMPLES):
        raise ValueError("Check sample identifiers in S5")
    samples = samples.loc[SAMPLES]
    if (samples["Treatment"] + "-" + samples["Batch"].astype(str)).tolist() != SAMPLES:
        raise ValueError("Sample labels and batch identifiers disagree")
    traits = samples.drop(columns=["Treatment", "Batch"]).T
    names = traits.index.map(trait_name)
    if traits.shape != (15, 18) or volatile.shape != (34, 18):
        raise ValueError("Check the dimensions of S4 and S5")
    counts = ["L. plantarum", "S. cerevisiae"]
    if traits.loc[~names.isin(counts)].eq("ND").any().any() or traits.eq("").any().any():
        raise ValueError("Unexpected missing measurement in S5")
    nd = traits.eq("ND")
    traits = traits.mask(nd).astype(float)
    if not np.array_equal(~np.isfinite(traits), nd):
        raise ValueError("Invalid measurement in S5")
    for frame in (areas, volatile, traits.loc[names.isin(TRAITS)]):
        if not np.isfinite(frame.values).all() or (frame.values <= 0).any():
            raise ValueError("Check for missing or nonpositive values")
    return info.loc[matrix.index].set_index("Metabolite"), areas, traits, volatile, classes


def normalize(areas):
    """Filter integrated peak areas by QC CV and normalize by median quotient."""
    x = areas[SAMPLES + QC].astype(float)
    if not x.index.is_unique or x.index.hasnans or x.index.isin([""]).any():
        raise ValueError("Compound IDs must be present and unique")
    if not np.isfinite(x.values).all() or (x < 0).any().any():
        raise ValueError("Expected complete, nonnegative peak areas")
    qc = x[QC]
    cv = qc.std(axis=1, ddof=1) / qc.mean(axis=1)
    retained = x.loc[cv <= 0.30]
    if retained.empty:
        raise ValueError("No metabolites passed QC")
    reference = retained[QC].median(axis=1)
    if (reference <= 0).any():
        raise ValueError("Invalid QC reference spectrum")
    factors = retained.div(reference, axis=0).median(axis=0)
    if (factors <= 0).any():
        raise ValueError("Nonpositive dilution factor")
    return cv, factors, retained.div(factors, axis=1)


def normalize_peaks(matrix, out):
    data = pd.read_csv(matrix, index_col="Compound ID", float_precision="round_trip")
    cv, factors, normalized = normalize(data)
    out.mkdir(parents=True, exist_ok=True)
    cv.rename("QC CV").to_csv(out / "qc_cv.csv")
    factors.rename("PQN factor").to_csv(out / "pqn_factors.csv", index_label="Sample")
    normalized.to_csv(out / "normalized.csv")
    print(f"Retained {len(normalized)} of {len(cv)} metabolites")


def figure_candidates(classes):
    # Compound names, plot labels and classes in Fig. 4.
    metabolites = [
        ('Luteolin', 'Luteolin', 'Flavonoid aglycones'),
        ('Apigenin', 'Apigenin', 'Flavonoid aglycones'),
        ('(S)-Naringenin', 'Naringenin', 'Flavonoid aglycones'),
        ('Diosmetin', 'Diosmetin', 'Flavonoid aglycones'),
        ('Chrysoeriol', 'Chrysoeriol', 'Flavonoid aglycones'),
        ('Diosmetin-7-O-beta-D-glucopyranoside', 'Diosmetin-7-O-glucoside', 'Flavonoid O-glycosides'),
        ('Isorhamnetin-3-O-glucoside', 'Isorhamnetin-3-O-glucoside', 'Flavonoid O-glycosides'),
        ('Luteolin 5-O-glucoside', 'Luteolin 5-O-glucoside', 'Flavonoid O-glycosides'),
        ('Isoorientin', 'Isoorientin', 'Flavonoid C-glycosides'),
        ('Vitexin', 'Vitexin', 'Flavonoid C-glycosides'),
        ('(Z)-p-Coumaric acid 4-O-beta-D-glucopyranoside', '(Z)-p-Coumaric acid 4-O-glucoside', 'Phenolic acids and derivatives'),
        ('Caffeate', 'Caffeic acid', 'Phenolic acids and derivatives'),
        ('Protocatechuic acid', 'Protocatechuic acid', 'Phenolic acids and derivatives'),
        ('Gallic acid', 'Gallic acid', 'Phenolic acids and derivatives'),
        ('Catechol', 'Catechol', 'Other phenolics'),
        ('Phenyllactic acid', 'Phenyllactic acid', 'Aryl lactic acids'),
        ('Hydroxyphenyllactic acid', 'Hydroxyphenyllactic acid', 'Aryl lactic acids'),
        ('Indolelactic acid', 'Indolelactic acid', 'Aryl lactic acids'),
        ('L-Alanyl-L-leucine', 'Ala-Leu', 'Peptides / amino acids'),
        ('L-Alanyl-L-Phenylalanine', 'Ala-Phe', 'Peptides / amino acids'),
        ('isoleucylglycine', 'Ile-Gly', 'Peptides / amino acids'),
        ('Methionine', 'Methionine', 'Peptides / amino acids'),
        ('4-Aminobutyric acid', 'γ-Aminobutyric acid', 'Peptides / amino acids'),
        ('valylglycine', 'Val-Gly', 'Peptides / amino acids'),
        ('Adenosine', 'Adenosine', 'Nucleosides'),
        ('Guanosine', 'Guanosine', 'Nucleosides'),
        ('Uridine', 'Uridine', 'Nucleosides'),
        ("5'-Methylthioadenosine", '5′-Methylthioadenosine', 'Nucleosides'),
        ('Glucose', 'Glucose', 'Central carbon / organic acids'),
        ('Phosphoenolpyruvic acid', 'Phosphoenolpyruvic acid', 'Central carbon / organic acids'),
        ('L-Lactic acid', 'Lactic acid', 'Central carbon / organic acids'),
        ('L-Malate', 'Malic acid', 'Central carbon / organic acids'),
        ('Succinic Acid', 'Succinic acid', 'Central carbon / organic acids'),
        ('NAD+', 'NAD⁺', 'Vitamins and cofactors'),
        ('NADH', 'NADH', 'Vitamins and cofactors'),
        ('Nicotinamide', 'Nicotinamide', 'Vitamins and cofactors'),
        ('Flavin adenine dinucleotide', 'Flavin adenine dinucleotide', 'Vitamins and cofactors'),
        ('Thiamine', 'Thiamine', 'Vitamins and cofactors'),
        ('sym-Homospermidine', 'sym-Homospermidine', 'Polyamine'),
        ('16-HYDROXYHEXADECANOIC ACID', '16-Hydroxyhexadecanoic acid', 'Hydroxy fatty acid'),
    ]
    panel = pd.DataFrame(metabolites, columns=["Source", "Display", "Class"])
    panel.insert(0, "Panel", "Fig4")
    volatile = pd.DataFrame({
        "Panel": "S4", "Source": classes.index, "Display": classes.index,
        "Class": classes.to_numpy(),
    })
    return pd.concat([panel, volatile], ignore_index=True)


def group_letters(p, means):
    """Split overlapping groups until no significant pair shares a letter."""
    sets = [frozenset(range(len(means)))]
    for i, j in combinations(range(len(means)), 2):
        if p[i, j] >= .05:
            continue
        split = set()
        for group in sets:
            if i in group and j in group:
                split.update([group - {i}, group - {j}])
            else:
                split.add(group)
        sets = [g for g in split if not any(g < other for other in split)]
    sets.sort(key=lambda g: (-means[sorted(g)].mean(), sorted(g)))
    return ["".join(ascii_lowercase[k] for k, g in enumerate(sets) if i in g)
            for i in range(len(means))]


def holm(pvalues):
    """Holm-adjusted p values in the original comparison order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(scaled))
    return adjusted


def endpoint_tests(traits, volatile):
    """Pair treatments by fermentation batch and adjust within each indicator."""
    levels = volatile.loc[VOLATILES].add_suffix(" (µg IS eq./kg)", axis="index")
    data = pd.concat([traits, levels], verify_integrity=True)
    summaries, pairs, diagnostics = [], [], []
    # SAMPLES orders each treatment by batch 1, 2, 3 independently of input row order.
    for label, row in data.loc[:, SAMPLES].iterrows():
        endpoint = trait_name(label)
        indicator, _, unit = label.partition(" (")
        unit = unit.removesuffix(")") or "Unitless"
        x = row.to_numpy(dtype=float).reshape(len(GROUPS), 3)
        detected = np.isfinite(x).sum(axis=1)
        if not np.isin(detected, [0, 3]).all():
            raise ValueError(f"Partial detection in {endpoint}")
        # Groups with all three counts below the detection limit remain ND.
        valid = np.flatnonzero(detected)
        if len(valid) < 2:
            raise ValueError(f"Too few quantifiable treatments for {endpoint}")
        y = x[valid]
        contrasts = list(combinations(range(len(valid)), 2))
        tests = []
        for i, j in contrasts:
            a, b = GROUPS[valid[i]], GROUPS[valid[j]]
            delta = y[i] - y[j]
            if np.ptp(delta) == 0:
                raise ValueError(f"Constant paired differences for {endpoint}: {a} vs {b}")
            test = stats.ttest_rel(y[i], y[j], alternative="two-sided")
            ci = test.confidence_interval(.95)  # Pointwise interval for A minus B.
            sw = stats.shapiro(delta)
            tests.append([indicator, unit, a, b, len(delta), delta.mean(),
                          ci.low, ci.high, test.pvalue])
            diagnostics.append([indicator, a, b, test.statistic, int(test.df),
                                sw.statistic, sw.pvalue])

        adjusted = np.ones((len(valid), len(valid)))
        corrected = holm([test_row[-1] for test_row in tests])
        for (i, j), test_row, p in zip(contrasts, tests, corrected):
            adjusted[i, j] = adjusted[j, i] = p
            pairs.append([*test_row, p])
        letters = dict(zip(valid, group_letters(adjusted, y.mean(axis=1))))
        for i, group in enumerate(GROUPS):
            if detected[i]:
                summaries.append([endpoint, group, 3, x[i].mean(), x[i].std(ddof=1), letters[i]])
            else:
                summaries.append([endpoint, group, 0, "ND", "ND", ""])

    return (
        pd.DataFrame(summaries, columns=["Endpoint", "Treatment", "Detected", "Mean", "SD", "Letters"]),
        pd.DataFrame(pairs, columns=["Indicator", "Unit", "Group A", "Group B", "Paired batches (n)",
                                     "Mean paired difference (A − B)", "95% CI lower bound",
                                     "95% CI upper bound", "Unadjusted p value", "Holm-adjusted p value"]),
        pd.DataFrame(diagnostics, columns=["Indicator", "Group A", "Group B", "Paired t", "df",
                                           "Shapiro-Wilk W", "Shapiro-Wilk p value"]),
    )


def pca(areas):
    # QC samples are projected on axes fitted to biological samples alone.
    x = np.log2(areas.T + 1)
    bio = x.loc[SAMPLES]
    scaled = (x - bio.mean()) / np.sqrt(bio.std(ddof=1))
    model = PCA(n_components=2, svd_solver="full").fit(scaled.loc[SAMPLES])
    scores = model.transform(scaled)
    axes = ["PC1", "PC2"]
    scores = pd.DataFrame(scores, index=x.index, columns=axes)
    scores.index.name = "Sample"
    variance = pd.Series(model.explained_variance_ratio_, index=axes, name="Variance fraction")
    return scores.reset_index(), variance.rename_axis("Axis").reset_index()


def q_squared(x, y):
    batch = np.tile(np.arange(3), 2)
    predictions = np.empty_like(y)
    for b in range(3):
        test = batch == b
        model = PLSRegression(n_components=1, scale=True)
        model.fit(x[~test], y[~test])
        predictions[test] = model.predict(x[test]).ravel()
    return 1 - np.sum((predictions - y)**2) / np.sum((y - y.mean())**2)


def pls_da(log_areas):
    models = []
    vip = {}
    y = np.repeat([1., 0.], 3)
    for left, right in CONTRASTS:
        name = f"{left} vs {right}"
        columns = [f"{g}-{i}" for g in (left, right) for i in (1, 2, 3)]
        x = log_areas[columns].to_numpy().T
        model = PLSRegression(n_components=1, scale=True).fit(x, y)
        w = model.x_weights_[:, 0]
        vip[name] = np.sqrt(len(w)) * np.abs(w) / np.linalg.norm(w)
        q2 = q_squared(x, y)
        # Swap the two labels independently in each of the three batches.
        null = []
        for first in product([0., 1.], repeat=3):
            labels = np.r_[first, 1 - np.asarray(first)]
            null.append(q_squared(x, labels))
        p = np.mean(np.asarray(null) >= q2 - 1e-12)
        models.append([name, model.score(x, y), q2, p])
    return pd.DataFrame(models, columns=["Comparison", "R²Y", "Q²", "Exact permutation p-value"]), vip


def cluster(areas, differential):
    keep = differential.loc[differential["Screening result"] != "Not selected", "Metabolite"]
    selected = areas.loc[areas.index.isin(keep), SAMPLES]
    means = selected.to_numpy().reshape(len(selected), len(GROUPS), 3).mean(axis=2)
    profiles = zscore(np.log2(means + 1), axis=1, ddof=0)
    fit = KMeans(n_clusters=3, random_state=42, n_init=50, tol=1e-8).fit(profiles)
    # Match the order of profiles in Fig. 3D by the position of their troughs.
    centers = fit.cluster_centers_
    third = int(centers[:, GROUPS.index("CF_SC")].argmin())
    first, second = sorted(set(range(3)) - {third}, key=lambda i: centers[i, 0])
    labels = {first: 1, second: 2, third: 3}
    df = pd.DataFrame(profiles, columns=GROUPS, index=selected.index)
    df.insert(0, "Cluster", [labels[i] for i in fit.labels_])
    return df.reset_index()


def heatmap(areas, candidates):
    panel = candidates.query("Panel == 'Fig4'").copy()
    log_values = np.log2(areas.loc[panel.Source, SAMPLES].to_numpy())
    panel[SAMPLES] = zscore(log_values, axis=1, ddof=1)
    return panel.drop(columns="Panel")


def posterior_variance(variance, abundance, df):
    """Non-robust limma-trend calculation for equal residual degrees of freedom."""
    # Four basis functions span a natural spline with two interior knots.
    knots = np.quantile(abundance, np.linspace(0, 1, 4))
    basis = CubicSpline(knots, np.eye(4), bc_type="natural")(abundance)
    z = np.log(variance) - digamma(df / 2) + np.log(df / 2)
    coef, _, rank, _ = np.linalg.lstsq(basis, z, rcond=None)
    fit = basis @ coef
    residual_var = np.sum((z - fit)**2) / (len(z) - rank)
    prior_var = residual_var - polygamma(1, df / 2)
    if prior_var <= 0:
        return np.exp(fit), df * len(variance)
    half_df = brentq(lambda x: polygamma(1, x) - prior_var, 1e-8, 1e10)
    prior = np.exp(fit + digamma(half_df) - np.log(half_df))
    prior_df = 2 * half_df
    posterior = (df * variance + prior_df * prior) / (df + prior_df)
    return posterior, min(df + prior_df, df * len(variance))


def compare(log_areas, vip, info):
    y = log_areas[SAMPLES].to_numpy()
    cube = y.reshape(len(y), len(GROUPS), 3)
    means = cube.mean(axis=2)
    abundance = y.mean(axis=1)
    # Balanced additive model: treatment means plus a common batch effect.
    residuals = (cube - means[:, :, None] - cube.mean(axis=1, keepdims=True)
                 + abundance[:, None, None])
    df = (len(GROUPS) - 1) * (cube.shape[2] - 1)
    variance = np.sum(residuals**2, axis=(1, 2)) / df
    if np.any(variance <= 0):
        raise ValueError("Invalid residual variance")
    post, df_total = posterior_variance(variance, abundance, df)
    se = np.sqrt(post * 2 / cube.shape[2])
    half_width = stats.t.ppf(0.975, df_total) * se
    results = []
    for left, right in CONTRASTS:
        name = f"{left} vs {right}"
        effect = means[:, GROUPS.index(left)] - means[:, GROUPS.index(right)]
        t = effect / se
        results.append(pd.DataFrame({
            "Comparison": name,
            "Metabolite index": info["Metabolite index"].to_numpy(),
            "Metabolite": log_areas.index,
            "Mean log2 abundance": abundance,
            "log2FC": effect,
            "FC": np.exp2(effect),
            "95% CI lower (log2FC)": effect - half_width,
            "95% CI upper (log2FC)": effect + half_width,
            "Moderated t": t,
            "p-value": 2 * stats.t.sf(np.abs(t), df_total),
            "VIP": vip[name],
        }))
    result = pd.concat(results, ignore_index=True)
    q = stats.false_discovery_control(result["p-value"], method="bh")
    result.insert(10, "BH q-value (global)", q)
    keep = (q < 0.05) & (result.VIP > 1)
    result["Screening result"] = np.select(
        [keep & (result.FC >= 1.2), keep & (result.FC <= 1 / 1.2)],
        ["Upregulated", "Downregulated"], default="Not selected",
    )
    return result


def count_changes(result):
    counts = pd.crosstab(result["Comparison"], result["Screening result"])
    counts = counts.reindex(index=result["Comparison"].unique(),
                            columns=["Upregulated", "Downregulated"], fill_value=0)
    counts.insert(0, "Total", counts.sum(axis=1))
    return counts.rename_axis("Comparison").reset_index()


def enrich(info, differential, folder):
    # Only pathway labels come from S3. Membership is derived from S1.
    labels = pd.read_excel(workbook(folder, 3), usecols=["KEGG pathway ID", "Pathway"])
    names = labels.drop_duplicates().set_index("KEGG pathway ID", verify_integrity=True)["Pathway"]
    pathways = defaultdict(set)
    features = {}
    for feature, row in info.iterrows():
        compound, ids = row["KEGG compound ID"], row["KEGG pathway IDs"]
        if not compound or not ids:
            continue
        features[feature] = compound
        for term in ids.split(";"):
            pathways[term.strip()].add(compound)
    if set(pathways) != set(names.index):
        raise ValueError("KEGG pathway annotations differ from the study mapping")
    universe = set(features.values())
    results = []
    for name in PATHWAY_CONTRASTS:
        selected = differential.loc[
            (differential["Comparison"] == name)
            & (differential["Screening result"] != "Not selected"), "Metabolite"
        ]
        hits = {f: features[f] for f in selected if f in features}
        ids = set(hits.values())
        rows = []
        for term, members in pathways.items():
            matched = members & ids
            n_hits = len(matched)
            p = hypergeom.sf(n_hits - 1, len(universe), len(members), len(ids))
            rows.append({
                "Comparison": name,
                "KEGG pathway ID": term,
                "Pathway": names.at[term],
                "Background compounds (N)": len(universe),
                "Differential compounds (n)": len(ids),
                "Pathway background compounds (K)": len(members),
                "Pathway differential compounds (k)": n_hits,
                "Rich factor": n_hits / len(members),
                "p-value": p,
                "Hit KEGG compound IDs": "; ".join(sorted(matched)),
                "Hit metabolite names": "; ".join(sorted(f for f in hits if hits[f] in matched)),
            })
        tab = pd.DataFrame(rows)
        tab.insert(9, "BH q-value", false_discovery_control(tab["p-value"], method="bh"))
        results.append(tab.sort_values(["p-value", "KEGG pathway ID"]))
    return pd.concat(results, ignore_index=True)


def rank_candidates(values, candidates):
    table = candidates.copy()
    x = values.loc[table.Source, SAMPLES].to_numpy().reshape(len(table), len(GROUPS), 3)
    table[GROUPS] = x.mean(axis=2)
    means = table[["CF_SC", "HI_SC", "LP_SC"]]
    table["max_min_ratio"] = means.max(axis=1) / means.min(axis=1)
    table["rank"] = table.groupby("Panel")["max_min_ratio"].rank(
        ascending=False, method="first"
    ).astype(int)
    table["displayed"] = table["rank"] <= 20
    return table


def association_tests(traits, areas, volatile, candidates):
    pool = candidates.groupby("Panel")["Source"].apply(list)
    if (not candidates.Source.is_unique or len(pool["Fig4"]) != 40
            or not set(pool["Fig4"]).issubset(areas.index)
            or set(pool["S4"]) != set(volatile.index)):
        raise ValueError("Unexpected set of candidates for Fig. 7")
    panels = {"A": (areas.index, TRAITS), "B": (volatile.index, TRAITS),
              "C": (areas.index, volatile.index)}
    values = pd.concat([traits.loc[TRAITS], areas[SAMPLES], volatile], verify_integrity=True)
    ranking = rank_candidates(values, candidates)
    chosen = ranking[ranking.displayed]
    labels = dict(zip(chosen.Source, chosen.Display))

    pairs = []
    for panel, (rows, cols) in panels.items():
        ij = pd.MultiIndex.from_product([rows, cols], names=["Source_row", "Source_column"])
        pairs.append(ij.to_frame(index=False).assign(Panel=panel))
    tests = pd.concat(pairs, ignore_index=True)[["Panel", "Source_row", "Source_column"]]
    i = values.index.get_indexer(tests.Source_row)
    j = values.index.get_indexer(tests.Source_column)
    ranks = stats.rankdata(values.to_numpy(), axis=1, method="average")
    for label, blocks in [("Pooled", 1), ("Adjusted", len(GROUPS))]:
        # Residualize global ranks against an intercept or treatment indicators.
        block = ranks.reshape(len(values), blocks, -1)
        residuals = (block - block.mean(axis=2, keepdims=True)).reshape(ranks.shape)
        norms = np.linalg.norm(residuals, axis=1)
        if (norms == 0).any():
            raise ValueError("A rank vector has no residual variation")
        unit = residuals / norms[:, None]
        rho = (unit[i] * unit[j]).sum(axis=1).clip(-1, 1)
        df = len(SAMPLES) - blocks - 1
        with np.errstate(divide="ignore"):
            p = 2 * stats.t.sf(abs(rho) * np.sqrt(df / (1 - rho**2)), df)
        tests[label + "_rho"] = rho
        tests[label + "_p"] = p
        tests[label + "_q"] = stats.false_discovery_control(p, method="bh")

    order = {key: i for i, key in enumerate(TRAITS + list(labels))}
    tests["displayed"] = tests.Source_row.isin(labels) & tests.Source_column.isin(order)
    panel = tests[tests.displayed].copy()
    panel["Row"] = panel.Source_row.map(labels)
    panel["Column"] = panel.Source_column.replace(labels)
    q = panel.Pooled_q
    panel["stars"] = np.select([q < .001, q < .01, q < .05], ["***", "**", "*"], default="")
    panel = panel.sort_values(["Panel", "Source_row", "Source_column"],
                              key=lambda x: x if x.name == "Panel" else x.map(order))
    return ranking.sort_values(["Panel", "rank"]), tests, panel


def check_table(actual, reference, keys, numeric, labels):
    a = actual.set_index(keys, verify_integrity=True).sort_index()
    b = reference.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, b.index, exact=False)
    for key in numeric:
        atol = 0 if key in {"p-value", "BH q-value (global)"} else 2e-12
        np.testing.assert_allclose(a[key].to_numpy(float), b[key].to_numpy(float),
                                   rtol=1e-9, atol=atol, err_msg=key)
    for key in labels:
        pd.testing.assert_series_equal(a[key], b[key], check_dtype=False)
    return len(a)


def verify_tables(folder, results):
    n = check_table(results["differential"], read_table(folder, 1, "Differential analysis"),
                ["Comparison", "Metabolite"],
                ["Mean log2 abundance", "log2FC", "FC", "95% CI lower (log2FC)",
                 "95% CI upper (log2FC)", "Moderated t", "p-value", "BH q-value (global)", "VIP"],
                ["Metabolite index", "Screening result"])
    print(f"S1  {n:,} differential tests matched")
    n = check_table(results["pls_da"], read_table(folder, 2), ["Comparison"],
                ["R²Y", "Q²", "Exact permutation p-value"], [])
    print(f"S2  {n} PLS-DA models matched")
    n = check_table(results["enrichment"], read_table(folder, 3),
                ["Comparison", "KEGG pathway ID"], ["Rich factor", "p-value", "BH q-value"],
                ["Pathway", "Background compounds (N)", "Differential compounds (n)",
                 "Pathway background compounds (K)", "Pathway differential compounds (k)",
                 "Hit KEGG compound IDs", "Hit metabolite names"])
    print(f"S3  {n} pathway tests matched")
    s4 = read_table(folder, 4, "IS equivalents").set_index("Compound")
    amounts = results["gc_ims"].set_index("Compound").loc[s4.index]
    for sample in SAMPLES:
        np.testing.assert_allclose(amounts[sample], s4[f"{sample} (µg IS eq./kg)"].astype(float),
                                   rtol=1e-10, err_msg=sample)
    for group in GROUPS:
        columns = [f"{group}-{i}" for i in (1, 2, 3)]
        for label, values in [("mean", amounts[columns].mean(axis=1)), ("SD", amounts[columns].std(axis=1))]:
            np.testing.assert_allclose(values, s4[f"{group} {label} (µg IS eq./kg)"].astype(float),
                                       rtol=1e-9, atol=2e-12, err_msg=group)
    print("S4  Peak ratios, means and standard deviations matched")
    summarized = results["summary"]
    data = read_table(folder, 5, "Biological replicates")
    for column in data.columns[3:]:
        key = trait_name(column)
        ref = summarized[summarized.Endpoint == key].set_index("Treatment")
        for group, block in data.groupby("Treatment"):
            observed = block[column]
            summary = ref.loc[group]
            if observed.eq("ND").all():
                if summary.Detected != 0 or summary.Mean != "ND" or summary.SD != "ND":
                    raise ValueError(f"ND mismatch for {key}, {group}")
            else:
                values = observed.astype(float)
                np.testing.assert_allclose([summary.Mean, summary.SD],
                                           [values.mean(), values.std()], rtol=1e-10)
    print("S5  Replicate summaries and non-detections matched")
    n = check_table(results["paired_comparisons"], read_table(folder, 5, "Paired comparisons"),
                    ["Indicator", "Group A", "Group B"],
                    ["Mean paired difference (A − B)", "95% CI lower bound", "95% CI upper bound",
                     "Unadjusted p value", "Holm-adjusted p value"],
                    ["Unit", "Paired batches (n)"])
    print(f"S5  {n} paired comparisons matched")


def analyse(folder):
    info, areas, traits, volatile, classes = read_inputs(folder)
    candidates = figure_candidates(classes)
    # Use the PQN-normalized peak areas in Table S1.
    log_areas = np.log2(areas[SAMPLES] + 1)
    results = {}
    results["gc_ims"] = volatile.reset_index()
    results["qc_correlations"] = areas[QC].corr().rename_axis("Sample").reset_index()
    results["pca_scores"], results["pca_variance"] = pca(areas)
    results["pls_da"], vip = pls_da(log_areas)
    diff = compare(log_areas, vip, info)
    results["differential"] = diff
    results["counts"] = count_changes(diff)
    results["clusters"] = cluster(areas, diff)
    results["heatmap"] = heatmap(areas, candidates)
    results["enrichment"] = enrich(info, diff, folder)
    results["pathways_shown"] = results["enrichment"].groupby("Comparison").head(15)
    results["ranking"], results["correlations"], results["fig7"] = association_tests(
        traits.rename(index=trait_name), areas, volatile, candidates
    )
    results["summary"], results["paired_comparisons"], results["paired_diagnostics"] = endpoint_tests(
        traits, volatile
    )
    results["log2_areas"] = log_areas.reset_index()
    return results


def main():
    parser = argparse.ArgumentParser(description="Analyse corn silk fermentation data")
    parser.add_argument("--tables", type=Path, default=ROOT, help="Supplementary workbooks")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="CSV output directory")
    parser.add_argument("--verify", action="store_true", help="Compare results with the supplementary tables")
    parser.add_argument("--peaks", type=Path, help="Also normalize a complete peak-area CSV with Compound ID and 21 sample columns")
    args = parser.parse_args()
    if args.peaks:
        normalize_peaks(args.peaks, args.out / "pqn")
    with threadpool_limits(limits=1):
        results = analyse(args.tables)
    if args.verify:
        verify_tables(args.tables, results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    print(f"Wrote {len(results)} files to {args.out}")


if __name__ == "__main__":
    main()
