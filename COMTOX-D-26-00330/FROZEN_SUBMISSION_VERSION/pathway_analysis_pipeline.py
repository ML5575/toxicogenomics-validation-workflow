"""
Pathway-analysis pipeline (steps 01-18, including housekeeping control).
Requires internet access (g:Profiler API) and: pandas, numpy, gseapy 1.3.2,
gprofiler-official 1.0.0, matplotlib.
"""
import os
import gc
import sys
import glob
import hashlib
import datetime
import numpy as np
import pandas as pd
import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gprofiler import GProfiler

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
N_PFBS, N_GSE = 45627, 19339
SEED = 125
SOURCES = ["GO:BP", "GO:MF", "GO:CC", "KEGG", "REAC"]

gpc = GProfiler(return_dataframe=True)


def gconvert(ids, chunk=1000, **kw):
    # chunked g:Profiler gconvert -> DataFrame[incoming, converted]
    parts = []
    n = -(-len(ids) // chunk)
    for i in range(0, len(ids), chunk):
        m = gpc.convert(organism="drerio", query=ids[i:i + chunk],
                        target_namespace="ENSG", **kw)
        parts.append(m[["incoming", "converted"]])
        print("converted chunk", i // chunk + 1, "of", n)
    out = pd.concat(parts, ignore_index=True)
    return out[out["converted"].notna() & (out["converted"] != "None")]


def load_gmt_genes(path):
    genes = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            genes.update(line.rstrip("\n").split("\t")[2:])
    return genes


def resolve_one_to_many(mapping, key_col, gmt_genes):
    # one gene per feature: prefer GMT-annotated candidate, tie-break alphabetical
    mapping = mapping.copy()
    mapping["in_gmt"] = mapping["gene"].isin(gmt_genes)
    mapping = mapping.sort_values([key_col, "in_gmt", "gene"],
                                  ascending=[True, False, True])
    return mapping.drop_duplicates(key_col, keep="first")[[key_col, "gene"]]


def collapse_to_gene(df, map_df, key_col):
    # merge statistics with mapping, keep largest |t| per gene
    d = df.merge(map_df, on=key_col, how="inner")
    d["abs_t"] = d["t"].abs()
    return d.sort_values("abs_t", ascending=False).drop_duplicates("gene")


def write_rnk(df, path):
    # deterministic order: t descending, gene ascending
    df[["gene", "t"]].sort_values(["t", "gene"], ascending=[False, True]).to_csv(
        path, sep="\t", index=False, header=False)


def run_gsea(rnk_path, gmt_path, tag):
    pre = gp.prerank(rnk=rnk_path, gene_sets=gmt_path, threads=4,
                     min_size=15, max_size=500, permutation_num=10000,
                     seed=SEED, outdir=os.path.join(RES, tag), format="png")
    res = pre.res2d.copy()
    del pre
    gc.collect()  # release permutation matrices before the next heavy step
    res.to_csv(os.path.join(RES, tag + "_summary.csv"), index=False)
    fdr = [c for c in res.columns if "FDR" in c][0]
    print(tag, "| terms tested:", len(res),
          "| FDR<0.05:", int((res[fdr] < 0.05).sum()))
    return res


def run_ora(genes, background, tag):
    print(tag, "| query genes:", len(genes), "| background:", len(background))
    if len(genes) < 3:
        print(tag, "| too few genes, skipped")
        return
    res = gpc.profile(organism="drerio", query=genes, sources=SOURCES,
                      domain_scope="custom", background=background,
                      significance_threshold_method="g_SCS",
                      user_threshold=0.05, no_evidences=False)
    if res is None or len(res) == 0:
        print(tag, "| no significant terms at g:SCS < 0.05")
        return
    want = ["source", "native", "name", "p_value", "term_size",
            "query_size", "intersection_size", "intersections"]
    cols = [c for c in want if c in res.columns]
    res = res[cols].sort_values("p_value")
    out = os.path.join(RES, "ora_" + tag + ".csv")
    res.to_csv(out, index=False)
    print(tag, "| significant terms:", len(res), "->", out)


def find_file(name):
    for root, _, files in os.walk(BASE):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


# ============ STEP 01: GO-only GMT + PFBS transcript->gene, collapse, rnk ============
src_gmt = os.path.join(BASE, r"gmt", "gprofiler_full_drerio.ENSG.gmt")
go_gmt = os.path.join(BASE, r"gmt\drerio_GO_all.ENSG.gmt")
n_go = 0
with open(src_gmt, encoding="utf-8") as fin, open(go_gmt, "w", encoding="utf-8") as fout:
    for line in fin:
        if line.startswith("GO:"):
            fout.write(line)
            n_go += 1
print("GO terms written to derived GMT:", n_go)
gmt_genes = load_gmt_genes(go_gmt)

# ---- run manifest: software versions and GMT checksums for the record ----
with open(os.path.join(RES, "python_session_info.txt"), "w") as fh:
    fh.write("date: %s\n" % datetime.date.today().isoformat())
    fh.write("python: %s\n" % sys.version.replace("\n", " "))
    for pkg, mod in [("pandas", pd), ("numpy", np), ("gseapy", gp),
                     ("gprofiler-official", __import__("gprofiler")),
                     ("matplotlib", matplotlib)]:
        fh.write("%s: %s\n" % (pkg, getattr(mod, "__version__", "unknown")))
    for f in [src_gmt, go_gmt]:
        fh.write("%s | md5: %s\n" % (os.path.basename(f),
                 hashlib.md5(open(f, "rb").read()).hexdigest()))
print("wrote python_session_info.txt")

df = pd.read_csv(os.path.join(BASE, r"inputs\Table_PFBS_dose_trend_full.csv"))
assert len(df) == N_PFBS, "unexpected row count"
mapping = gconvert(df["transcript"].tolist())
mapping.columns = ["transcript", "gene"]
mapping = resolve_one_to_many(mapping, "transcript", gmt_genes)
print("mapping rows after one-to-many resolution:", len(mapping))

best = collapse_to_gene(df, mapping, "transcript")
print("transcripts in:", len(df), "| unique genes out:", len(best))
best[["transcript", "gene", "t", "P.Value", "adj.P.Val"]].to_csv(
    os.path.join(RES, "PFBS_transcript_to_gene_collapsed.csv"), index=False)
write_rnk(best, os.path.join(RES, "PFBS_ranked_genes.rnk"))

# ============ STEP 02: gate, GMT namespace must overlap the ranking ============
terms = {}
with open(src_gmt, encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        terms[parts[0]] = parts[2:]
go_terms = {k: v for k, v in terms.items() if k.startswith("GO:")}
rnk = pd.read_csv(os.path.join(RES, "PFBS_ranked_genes.rnk"), sep="\t",
                  header=None, names=["gene", "t"])
overlap = len(set(g for v in go_terms.values() for g in v) & set(rnk["gene"]))
overlap_fraction = overlap / len(rnk)
print("total terms:", len(terms), "| GO terms:", len(go_terms),
      "| ranked genes:", len(rnk), "| overlap:", overlap,
      "| overlap fraction: %.3f" % overlap_fraction)
assert overlap_fraction > 0.6, "GATE FAIL - namespace mismatch, stop"

# ============ STEP 03: PFBS GSEA prerank (10,000 permutations, seed 125) ============
run_gsea(os.path.join(RES, "PFBS_ranked_genes.rnk"), go_gmt, "gsea_pfbs_go_10k")

# ============ STEP 04: annotate PFBS summary (GO names + lead-edge symbols) ============
go_names = {}
with open(go_gmt, encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        go_names[parts[0]] = parts[1]

gmap = pd.read_csv(find_file("ensembl_drerio_gene_symbol_map.tsv"), sep="\t")
gmap.columns = [c.strip() for c in gmap.columns]
gmap = gmap.dropna(subset=["Gene name"])
SYM = dict(zip(gmap["Gene stable ID"], gmap["Gene name"]))


def annotate(summary_csv, out_csv):
    res = pd.read_csv(summary_csv)
    res["GO_name"] = res["Term"].map(go_names)
    res["Lead_symbols"] = res["Lead_genes"].apply(
        lambda c: "" if pd.isna(c) else ",".join(
            SYM.get(i.strip(), i.strip())
            for i in str(c).replace(";", ",").split(",") if i.strip()))
    res["direction"] = res["NES"].apply(lambda x: "up" if x > 0 else "down")
    res.sort_values("NES", ascending=False).to_csv(out_csv, index=False)
    print(os.path.basename(out_csv), "| rows:", len(res))

annotate(os.path.join(RES, "gsea_pfbs_go_10k_summary.csv"),
         os.path.join(RES, "gsea_pfbs_go_10k_summary_annotated.csv"))

# ============ STEP 05: GSE319292 Entrez -> Ensembl, per-arm rankings ============
arms = {"arsenic": r"inputs\Table_GSE319292_arsenic_trend_full.csv",
        "uranium": r"inputs\Table_GSE319292_uranium_trend_full.csv"}
first = pd.read_csv(os.path.join(BASE, arms["arsenic"]))
assert len(first) == N_GSE, "unexpected row count"
conv = gconvert(first["transcript"].astype(str).tolist(), chunk=4000,
                numeric_namespace="ENTREZGENE_ACC")
conv.columns = ["entrez", "gene"]
print("mapping rows:", len(conv))
conv = resolve_one_to_many(conv, "entrez", gmt_genes)
print("mapping rows after one-to-many resolution:", len(conv))

for arm, rel in arms.items():
    d = pd.read_csv(os.path.join(BASE, rel))
    assert len(d) == N_GSE, arm + ": unexpected row count"
    d["entrez"] = d["transcript"].astype(str)
    d = collapse_to_gene(d, conv, "entrez")
    assert not d["gene"].duplicated().any(), arm + ": duplicated genes"
    d[["transcript", "gene", "t", "P.Value", "adj.P.Val"]].to_csv(
        os.path.join(RES, "GSE319292_" + arm + "_gene_table.csv"), index=False)
    write_rnk(d, os.path.join(RES, "GSE319292_" + arm + "_ranked_genes.rnk"))
    print(arm, "| genes out:", len(d),
          "| in GMT universe:", int(d["gene"].isin(gmt_genes).sum()))

# ============ STEP 06: GSE319292 GSEA prerank, both arms (10,000 permutations) ============
for arm in ["arsenic", "uranium"]:
    run_gsea(os.path.join(RES, "GSE319292_" + arm + "_ranked_genes.rnk"),
             go_gmt, "gsea_gse319292_" + arm + "_go_10k")

# ============ STEP 07: annotate GSE319292 summaries ============
for arm in ["arsenic", "uranium"]:
    annotate(os.path.join(RES, "gsea_gse319292_" + arm + "_go_10k_summary.csv"),
             os.path.join(RES, "gsea_gse319292_" + arm + "_go_10k_summary_annotated.csv"))

# ============ STEP 08: ORA on PFBS union sets (21 FDR / 5 Bonferroni) ============
trend = pd.read_csv(os.path.join(BASE, r"inputs\Table_PFBS_dose_trend_full.csv"))
ftest = pd.read_csv(os.path.join(BASE, r"inputs\Table_PFBS_F_test_full.csv"))
assert len(trend) == N_PFBS and len(ftest) == N_PFBS

fdr_trend = set(trend.loc[trend["adj.P.Val"] < 0.05, "transcript"])
fdr_ftest = set(ftest.loc[ftest["adj.P.Val"] < 0.05, "transcript"])
bonf_trend = set(trend.loc[trend["P.Value"] < 0.05 / N_PFBS, "transcript"])
bonf_ftest = set(ftest.loc[ftest["P.Value"] < 0.05 / N_PFBS, "transcript"])
fdr_union = fdr_trend | fdr_ftest
bonf_union = bonf_trend | bonf_ftest
print("FDR union:", len(fdr_union), "| Bonferroni union:", len(bonf_union))
assert len(fdr_union) == 21 and len(bonf_union) == 5, "manuscript counts not reproduced"

collapsed = pd.read_csv(os.path.join(RES, "PFBS_transcript_to_gene_collapsed.csv"))
bg_pfbs = sorted(collapsed["gene"].unique())
tx2gene_collapsed = dict(zip(collapsed["transcript"], collapsed["gene"]))

query_tx = sorted(fdr_union)
uc = gconvert(query_tx)
uc.columns = ["transcript", "gene"]
uc = resolve_one_to_many(uc, "transcript", gmt_genes)
agree = sum(1 for t, g in zip(uc["transcript"], uc["gene"])
            if tx2gene_collapsed.get(t) == g)
n_check = sum(1 for t in uc["transcript"] if t in tx2gene_collapsed)
print("agreement with collapsed mapping:", agree, "of", n_check)

tx2gene = dict(zip(uc["transcript"], uc["gene"]))
fdr_genes = sorted({tx2gene[t] for t in fdr_union if t in tx2gene})
bonf_genes = sorted({tx2gene[t] for t in bonf_union if t in tx2gene})
fdr_genes = [g for g in fdr_genes if g in bg_pfbs]
bonf_genes = [g for g in bonf_genes if g in bg_pfbs]
print("FDR set:", len(fdr_union), "transcripts ->", len(fdr_genes), "genes")
print("Bonferroni set:", len(bonf_union), "transcripts ->", len(bonf_genes), "genes")

qtbl = pd.DataFrame({"transcript": query_tx})
qtbl["gene"] = qtbl["transcript"].map(tx2gene)
qtbl["in_trend"] = qtbl["transcript"].isin(fdr_trend | bonf_trend)
qtbl["in_ftest"] = qtbl["transcript"].isin(fdr_ftest | bonf_ftest)
qtbl["set"] = qtbl["transcript"].apply(
    lambda t: "both_sets" if t in bonf_union else "fdr_only")
qtbl.to_csv(os.path.join(RES, "ora_pfbs_query_genes.csv"), index=False)

run_ora(fdr_genes, bg_pfbs, "pfbs_fdr_significant")
run_ora(bonf_genes, bg_pfbs, "pfbs_bonferroni")

# ============ STEP 09: ORA for GSE319292 arsenic/uranium trend arms ============
for arm in ["arsenic", "uranium"]:
    gt = pd.read_csv(os.path.join(RES, "GSE319292_" + arm + "_gene_table.csv"))
    background = sorted(gt["gene"].unique())
    sets = {"fdr": gt[gt["adj.P.Val"] < 0.05],
            "bonferroni": gt[gt["P.Value"] < 0.05 / N_GSE]}
    for tag, sub in sets.items():
        run_ora(sorted(sub["gene"].unique()), background,
                "gse319292_" + arm + "_" + tag)

# ============ STEP 10: ORA on nested-LOOCV classifier features (core/union) ============
pfbs_feat = pd.read_csv(os.path.join(BASE, r"inputs\Table_PFBS_top100_classifier_features.csv"))
tx = sorted(pfbs_feat["feature"].unique())
fc = gconvert(tx)
fc.columns = ["feature", "gene"]
fc = resolve_one_to_many(fc, "feature", gmt_genes)
pfbs_map = dict(zip(fc["feature"], fc["gene"]))
pfbs_core = sorted({pfbs_map[f] for f in pfbs_feat.loc[pfbs_feat["n_folds"] == 12, "feature"]
                    if f in pfbs_map})
pfbs_union = sorted({pfbs_map[f] for f in pfbs_feat["feature"] if f in pfbs_map})
run_ora(pfbs_core, bg_pfbs, "pfbs_top100_core")
run_ora(pfbs_union, bg_pfbs, "pfbs_top100_union")

gse_feat = pd.read_csv(os.path.join(BASE, r"inputs\Table_GSE319292_top100_classifier_features.csv"))
gse_feat["feature"] = gse_feat["feature"].astype(str)
gene_tbl = pd.read_csv(os.path.join(RES, "GSE319292_arsenic_gene_table.csv"))
gene_tbl["transcript"] = gene_tbl["transcript"].astype(str)
gse_map = dict(zip(gene_tbl["transcript"], gene_tbl["gene"]))
bg_gse = sorted(gene_tbl["gene"].unique())
gse_core = sorted({gse_map[f] for f in gse_feat.loc[gse_feat["n_folds"] == 24, "feature"]
                   if f in gse_map})
gse_union = sorted({gse_map[f] for f in gse_feat["feature"] if f in gse_map})
run_ora(gse_core, bg_gse, "gse319292_top100_core")
run_ora(gse_union, bg_gse, "gse319292_top100_union")


# ============ STEP 11: negative controls, two label-permutation PFBS tables ============
nfirst = pd.read_csv(os.path.join(BASE, r"inputs\Table_PFBS_null1_dose_trend_full.csv"))
assert len(nfirst) == N_PFBS
ncv = gconvert(nfirst["transcript"].tolist(), chunk=4000)
ncv.columns = ["transcript", "gene"]
print("mapping rows BEFORE resolution:", len(ncv))
multi = ncv["transcript"].value_counts()
print("transcripts with >1 gene candidate:", int((multi > 1).sum()),
      "| share: %.2f%%" % (100 * (multi > 1).mean()))
ncv = resolve_one_to_many(ncv, "transcript", gmt_genes)
n_tx2gene = dict(zip(ncv["transcript"], ncv["gene"]))

for tag in ["null1", "null2"]:
    nd = pd.read_csv(os.path.join(BASE, "inputs\\Table_PFBS_" + tag + "_dose_trend_full.csv"))
    assert len(nd) == N_PFBS
    nd["gene"] = nd["transcript"].map(n_tx2gene)
    nd = nd.dropna(subset=["gene"])
    nd["abs_t"] = nd["t"].abs()
    nd = nd.sort_values("abs_t", ascending=False).drop_duplicates("gene", keep="first")
    rnk_path = os.path.join(RES, "PFBS_" + tag + "_ranked_genes.rnk")
    write_rnk(nd, rnk_path)
    print(tag, "| genes out:", len(nd))
    run_gsea(rnk_path, go_gmt, "gsea_pfbs_" + tag + "_go_10k")

# ============ STEP 12: sensitivity, alphabetical-only resolution rule ============
acv = gconvert(df["transcript"].tolist(), chunk=4000)
acv.columns = ["transcript", "gene"]
acv = acv.sort_values(["transcript", "gene"]).drop_duplicates("transcript", keep="first")
print("mapping rows after alphabetical resolution:", len(acv))

adf = df.copy()
adf["gene"] = adf["transcript"].map(dict(zip(acv["transcript"], acv["gene"])))
adf = adf.dropna(subset=["gene"])
adf["abs_t"] = adf["t"].abs()
adf = adf.sort_values("abs_t", ascending=False).drop_duplicates("gene", keep="first")
write_rnk(adf, os.path.join(RES, "PFBS_ranked_genes_alpha.rnk"))
print("genes out:", len(adf))
res_alpha = run_gsea(os.path.join(RES, "PFBS_ranked_genes_alpha.rnk"),
                     go_gmt, "gsea_pfbs_go_10k_alpha")

fdr_a = [c for c in res_alpha.columns if "FDR" in c][0]
sig_alpha = set(res_alpha.loc[res_alpha[fdr_a] < 0.05, "Term"])
prim = pd.read_csv(os.path.join(RES, "gsea_pfbs_go_10k_summary.csv"))
fdr_p = [c for c in prim.columns if "FDR" in c][0]
sig_prim = set(prim.loc[prim[fdr_p] < 0.05, "Term"])
print("primary FDR terms:", len(sig_prim),
      "| recovered in alpha run:", len(sig_prim & sig_alpha),
      "| alpha-only terms:", len(sig_alpha - sig_prim))

# ============ STEP 13: null vs real overlap and NES concordance ============
real = pd.read_csv(os.path.join(RES, "gsea_pfbs_go_10k_summary.csv"))
fdr_r = [c for c in real.columns if "FDR" in c][0]
r_terms = set(real.loc[real[fdr_r] < 0.05, "Term"])
r_nes = real.set_index("Term")["NES"]
print("real FDR<0.05 terms:", len(r_terms))
for tag in ["null1", "null2"]:
    n = pd.read_csv(os.path.join(RES, "gsea_pfbs_" + tag + "_go_10k_summary.csv"))
    fdr_n = [c for c in n.columns if "FDR" in c][0]
    n_terms = set(n.loc[n[fdr_n] < 0.05, "Term"])
    n_nes = n.set_index("Term")["NES"]
    ov = r_terms & n_terms
    same = sum(1 for t in ov if r_nes[t] * n_nes[t] > 0)
    both = r_nes.to_frame("real").join(n_nes.to_frame("null"), how="inner")
    print(tag, "| FDR<0.05:", len(n_terms), "| overlap with real:", len(ov),
          "| same direction:", same, "of", len(ov),
          "| NES corr: r =", round(both["real"].corr(both["null"]), 3),
          "| rho =", round(both["real"].corr(both["null"], method="spearman"), 3))

# ============ STEP 14: dose-shuffle geometry (200,000 shuffles) ============
rng = np.random.default_rng(SEED)
d = np.array([0] * 3 + [7] * 3 + [70] * 3 + [700] * 3, dtype=float)
cors = np.array([np.corrcoef(d, rng.permutation(d))[0, 1] for _ in range(200000)])
print("shuffles:", len(cors))
print("min cor:", round(cors.min(), 3), "| max cor:", round(cors.max(), 3))
for t in [0.25, 0.3, 0.35, 0.4]:
    print("P(cor < -%.2f): %.1f%%" % (t, 100 * (cors < -t).mean()))
print("P(|cor| > 0.25): %.1f%%" % (100 * (np.abs(cors) > 0.25).mean()))

# ============ STEP 15: uranium mapping attrition check ============
t = pd.read_csv(os.path.join(BASE, r"inputs\Table_GSE319292_uranium_trend_full.csv"))
g = pd.read_csv(os.path.join(RES, "GSE319292_uranium_gene_table.csv"))
fdr_col = [c for c in t.columns if "adj" in c.lower()][0]
p_col = [c for c in t.columns
         if c.lower().replace(".", "") in ("pvalue", "pval") or c.lower() == "p.value"][0]
sig_fdr = set(t.loc[t[fdr_col] < 0.05, t.columns[0]].astype(str))
sig_bon = set(t.loc[t[p_col] < 0.05 / len(t), t.columns[0]].astype(str))
mapped = set(g["transcript"].astype(str))
print("FDR genes:", len(sig_fdr), "| retained after mapping:", len(sig_fdr & mapped))
print("Bonferroni genes:", len(sig_bon), "| retained after mapping:", len(sig_bon & mapped))

# ============ STEP 16: build Supplementary Table S8 (ORA suite) ============
SETS = [
    ("PFBS", "FDR-significant union (21 transcripts)", 20, None),
    ("PFBS", "Bonferroni-surviving", 5, None),
    ("PFBS", "Classifier core (all folds)", 24, None),
    ("PFBS", "Classifier union (any fold)", 544, "ora_pfbs_top100_union.csv"),
    ("GSE319292", "Arsenic FDR-significant", 34, "ora_gse319292_arsenic_fdr.csv"),
    ("GSE319292", "Arsenic Bonferroni-surviving", 12, "ora_gse319292_arsenic_bonferroni.csv"),
    ("GSE319292", "Uranium FDR-significant (1409 trend-level)", 1360, "ora_gse319292_uranium_fdr.csv"),
    ("GSE319292", "Uranium Bonferroni-surviving", 12, "ora_gse319292_uranium_bonferroni.csv"),
    ("GSE319292", "Classifier core (all folds)", 61, "ora_gse319292_top100_core.csv"),
    ("GSE319292", "Classifier union (any fold)", 240, "ora_gse319292_top100_union.csv"),
]
EXPECTED = {("PFBS", "Classifier union (any fold)"): 6,
            ("GSE319292", "Arsenic FDR-significant"): 11,
            ("GSE319292", "Arsenic Bonferroni-surviving"): 5,
            ("GSE319292", "Uranium FDR-significant (1409 trend-level)"): 67,
            ("GSE319292", "Uranium Bonferroni-surviving"): 11,
            ("GSE319292", "Classifier core (all folds)"): 10,
            ("GSE319292", "Classifier union (any fold)"): 10}


def is_root(d):
    return (d["name"].str.contains("root term", case=False, na=False)
            | d["native"].str.endswith(":00000"))


for f in glob.glob(os.path.join(RES, "ora_pfbs*.csv")):
    name = os.path.basename(f)
    if name in ("ora_pfbs_top100_union.csv", "ora_pfbs_query_genes.csv",
                "ora_pfbs_fdr_significant.csv"):
        continue
    dd = pd.read_csv(f)
    if len(dd) > 0:
        raise SystemExit("UNEXPECTED nonempty PFBS ORA file: " + name)

rows = []
for dataset, label, n, fname in SETS:
    if fname is None:
        count = 0
        rows.append({"Dataset": dataset, "Query set": label, "Query genes (n)": n,
                     "Source": "", "Term ID": "",
                     "Term name": "no significant terms (g:SCS p < 0.05)",
                     "g:SCS p-value": "", "Term size": "",
                     "Intersection size": "", "Intersection genes": ""})
    else:
        path = os.path.join(RES, fname)
        assert os.path.exists(path), "missing expected result file: " + path
        d0 = pd.read_csv(path)
        qs = d0["query_size"].unique()
        assert len(qs) == 1 and int(qs[0]) == n, "query_size mismatch in " + fname
        d0 = d0[~is_root(d0)]
        count = len(d0)
        assert count > 0, fname + " has no terms after root-term filtering"
        for _, r in d0.iterrows():
            rows.append({"Dataset": dataset, "Query set": label, "Query genes (n)": n,
                         "Source": r["source"], "Term ID": r["native"],
                         "Term name": r["name"], "g:SCS p-value": r["p_value"],
                         "Term size": r["term_size"],
                         "Intersection size": r["intersection_size"],
                         "Intersection genes": r["intersections"]})
    exp = EXPECTED.get((dataset, label), 0)
    print(dataset, "|", label, "| n =", n, "| terms =", count,
          "| expected", exp, "|", "OK" if count == exp else "MISMATCH")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "Table_S8_ORA_suite.csv"), index=False)
print("wrote Table_S8_ORA_suite.csv | rows:", len(out),
      "| term rows:", int((out["Term ID"] != "").sum()),
      "(expected 120 term rows + 3 empty-set rows = 123)")

# ============ STEP 17: Fig. S10, ORA contrast ============
suite = pd.read_csv(os.path.join(RES, "Table_S8_ORA_suite.csv"))
TOP_N = 10
SOURCE_COLORS = {"KEGG": "#1f77b4", "REAC": "#2ca02c", "GO:BP": "#d62728",
                 "GO:CC": "#9467bd", "GO:MF": "#8c564b"}
PFBS_ORDER = ["FDR-significant union (21 transcripts)", "Bonferroni-surviving",
              "Classifier core (all folds)", "Classifier union (any fold)"]
GSE_ORDER = ["Arsenic FDR-significant", "Arsenic Bonferroni-surviving",
             "Uranium FDR-significant (1409 trend-level)", "Uranium Bonferroni-surviving",
             "Classifier core (all folds)", "Classifier union (any fold)"]


def terms_for(dataset, label, top_n=None):
    d = suite[(suite["Dataset"] == dataset) & (suite["Query set"] == label)]
    d = d[d["Term ID"].notna() & (d["Term ID"] != "")]
    d = d.sort_values("g:SCS p-value")
    return d.head(top_n) if top_n else d


def draw_panel(ax, dataset, order, top_n, title):
    y = 0
    ylabels, ypos = [], []
    for label in order:
        d = terms_for(dataset, label, top_n)
        n_total = len(terms_for(dataset, label))
        hdr = "%s  (%d terms)" % (label, n_total)
        y -= 1
        ylabels.append(hdr)
        ypos.append(y)
        if len(d) == 0:
            ax.text(1.45, y, "no significant terms (g:SCS p < 0.05)",
                    va="center", fontsize=8, style="italic", color="grey")
        else:
            for _, r in d.iterrows():
                y -= 1
                name = str(r["Term name"])
                name = name if len(name) <= 48 else name[:45] + "..."
                ylabels.append(name)
                ypos.append(y)
                ax.scatter(-np.log10(r["g:SCS p-value"]), y,
                           s=15 * np.sqrt(r["Intersection size"]),
                           color=SOURCE_COLORS.get(r["Source"], "black"),
                           alpha=0.85, edgecolors="none", zorder=3)
        y -= 0.5
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=7.5)
    for tick, lab in zip(ax.get_yticklabels(), ylabels):
        if "terms)" in lab:
            tick.set_fontweight("bold")
            tick.set_fontsize(8.5)
    ax.axvline(-np.log10(0.05), color="grey", ls="--", lw=0.8, zorder=1)
    ax.set_xlabel("-log10(g:SCS p-value)", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.set_ylim(y - 0.5, 0)
    ax.grid(axis="x", alpha=0.25, zorder=0)


fig, (axA, axB) = plt.subplots(2, 1, figsize=(8.5, 11),
                               gridspec_kw={"height_ratios": [1, 2.6], "hspace": 0.35})
draw_panel(axA, "PFBS", PFBS_ORDER, None,
           "A  PFBS (GSE228670): no enrichment in any feature set")
draw_panel(axB, "GSE319292", GSE_ORDER, TOP_N,
           "B  GSE319292: coherent programs (top %d terms per set)" % TOP_N)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=s)
           for s, c in SOURCE_COLORS.items()]
axB.legend(handles=handles, loc="lower right", fontsize=8, frameon=False,
           title="Source", title_fontsize=8)
fig.text(0.99, 0.005, "point size = intersection size; dashed line: p = 0.05",
         ha="right", fontsize=7, color="grey")
fig.savefig(os.path.join(RES, "Fig_S10_ORA_contrast.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(RES, "Fig_S10_ORA_contrast.pdf"), bbox_inches="tight")
print("wrote Fig_S10_ORA_contrast.png and .pdf")

# ============ STEP 18: housekeeping-gene control ============
# Canonical zebrafish reference genes must be present in every ranking and
# must not be dose-responsive (adj.P.Val >= 0.05 in all three trend tables).
HK = ["gapdh", "actb1", "b2m", "rpl13a", "eef1a1l1", "hprt1"]
hk = gconvert(HK)
hk.columns = ["symbol", "gene"]
hk = resolve_one_to_many(hk, "symbol", gmt_genes)
print("housekeeping in GMT universe:", int(hk["gene"].isin(gmt_genes).sum()),
      "of", len(hk))

hk_tables = {"PFBS": pd.read_csv(os.path.join(RES, "PFBS_transcript_to_gene_collapsed.csv")),
             "arsenic": pd.read_csv(os.path.join(RES, "GSE319292_arsenic_gene_table.csv")),
             "uranium": pd.read_csv(os.path.join(RES, "GSE319292_uranium_gene_table.csv"))}
rows = []
for _, r in hk.iterrows():
    row = {"symbol": r["symbol"], "gene": r["gene"]}
    for name, tab in hk_tables.items():
        hit = tab[tab["gene"] == r["gene"]]
        row[name + "_present"] = bool(len(hit))
        row[name + "_t"] = round(float(hit["t"].iloc[0]), 3) if len(hit) else np.nan
        row[name + "_FDR"] = float(hit["adj.P.Val"].iloc[0]) if len(hit) else np.nan
    rows.append(row)
hk_tab = pd.DataFrame(rows)
hk_tab.to_csv(os.path.join(RES, "housekeeping_control.csv"), index=False)
print(hk_tab.to_string(index=False))
fdr_cols = [c for c in hk_tab.columns if c.endswith("_FDR")]
n_sig = int((hk_tab[fdr_cols] < 0.05).sum().sum())
print("housekeeping genes at FDR < 0.05:", n_sig, "(expected 0)")
print("ALL STEPS COMPLETE")