"""Compare Part II (LLM) AUROC with Part I (authors' code).

    python compare_results.py PART1.csv PART2.csv [TOL_PP]   # TOL_PP defaults to 3
    python compare_results.py                                # self-test

Both CSVs use: method,artefact,similar/dissimilar,fold,AUROC,AURC,FPR@TPR80
Only rows with the same method, artefact, set and fold in both files are compared;
AUROC is then averaged over those shared folds.
"""
import io
import sys

import pandas as pd

KEY = ["method", "artefact", "similar/dissimilar"]


def load(src):
    df = pd.read_csv(src)
    df["method"] = df["method"].str.lower()  # Part I writes "mahalanobis", the task asks for "Mahalanobis"
    return df[KEY + ["fold", "AUROC"]]


def compare(part1, part2, tol_pp=3.0):
    m = load(part1).merge(load(part2), on=KEY + ["fold"], suffixes=("_I", "_II"))
    per_set = m.groupby(KEY, as_index=False)[["AUROC_I", "AUROC_II"]].mean()
    per_set["diff_pp"] = 100 * (per_set.AUROC_II - per_set.AUROC_I)
    per_set["within_tol"] = per_set.diff_pp.abs() <= tol_pp

    w = per_set.pivot_table(index=["method", "artefact"], columns="similar/dissimilar", values=["AUROC_I", "AUROC_II"])
    delta = pd.DataFrame({p: 100 * (w[f"AUROC_{p}"]["similar"] - w[f"AUROC_{p}"]["dissimilar"]) for p in ("I", "II")})
    delta.columns = ["delta_I_pp", "delta_II_pp"]
    delta["same_sign"] = delta.delta_I_pp * delta.delta_II_pp > 0
    return per_set, delta.reset_index()


def selftest():
    head = "method,artefact,similar/dissimilar,fold,AUROC,AURC,FPR@TPR80\n"
    p1 = io.StringIO(head + "mahalanobis,ink,similar,0,0.80,,\nmahalanobis,ink,dissimilar,0,0.60,,\n"
                            "MCP,ink,similar,0,0.70,,\nMCP,ink,dissimilar,0,0.68,,\n"
                            "ViM,ink,similar,0,0.5,,\nViM,ink,dissimilar,0,0.5,,\n")
    p2 = io.StringIO(head + "Mahalanobis,ink,similar,0,0.82,0.1,0.3\nMahalanobis,ink,dissimilar,0,0.70,0.1,0.3\n"
                            "MCP,ink,similar,0,0.60,0.1,0.3\nMCP,ink,dissimilar,0,0.65,0.1,0.3\n"
                            "MCP,ink,similar,1,0.99,0.1,0.3\n")
    per_set, delta = compare(p1, p2)
    assert len(per_set) == 4, per_set  # ViM (Part I only) and fold 1 (Part II only) are dropped
    s = per_set.set_index(["method", "similar/dissimilar"])
    assert s.loc[("mahalanobis", "similar"), "within_tol"]  # 2 pp
    assert abs(s.loc[("mahalanobis", "dissimilar"), "diff_pp"] - 10) < 1e-9
    assert not s.loc[("mahalanobis", "dissimilar"), "within_tol"]
    d = delta.set_index("method")
    assert abs(d.loc["mahalanobis", "delta_I_pp"] - 20) < 1e-9 and abs(d.loc["mahalanobis", "delta_II_pp"] - 12) < 1e-9
    assert d.loc["mahalanobis", "same_sign"] and not d.loc["mcp", "same_sign"]  # MCP: +2 pp vs -5 pp
    print("self-test passed")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        selftest()
        sys.exit()
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    per_set, delta = compare(sys.argv[1], sys.argv[2], tol)
    pd.set_option("display.precision", 3)
    print(per_set.to_string(index=False), "\n")
    print(delta.to_string(index=False), "\n")
    print(f"{per_set.within_tol.sum()}/{len(per_set)} AUROCs within +/-{tol:g} pp of Part I; "  # ASCII: Windows console is cp1252
          f"delta has the same sign for {delta.same_sign.sum()}/{len(delta)} methods.")
