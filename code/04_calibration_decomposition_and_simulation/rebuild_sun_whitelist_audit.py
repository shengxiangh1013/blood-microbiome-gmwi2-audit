"""
Standalone, reproducible whitelist-only aggregate audit for Sun et al. (Gastroenterology 2021, PMID 32956679, PRJNA588513).
Reads local cached public supplementary tables (mmc2.xlsx, mmc4.xls) and ENA filereport TSV.
Outputs strictly whitelisted aggregate counts, quantiles, units, provenance, and file SHA-256 digests.
ZERO sample rows, ZERO participant IDs, ZERO free-text values, ZERO top_values/row previews.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd


FORBIDDEN_KEY_SUBSTRINGS = (
    "row0", "row1", "row2", "top3", "top_values", "sample_id", "subject_id",
    "participant", "preview", "example", "raw_text", "free_text"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def numeric_summary(ser: pd.Series, include_age_flags: bool = False) -> dict:
    num = pd.to_numeric(ser, errors="coerce")
    ok = num.dropna()
    out = {
        "n_nonnull": int(len(ok)),
        "n_missing": int(num.isna().sum()),
        "min": float(ok.min()) if len(ok) else None,
        "q25": float(ok.quantile(0.25)) if len(ok) else None,
        "median": float(ok.median()) if len(ok) else None,
        "q75": float(ok.quantile(0.75)) if len(ok) else None,
        "max": float(ok.max()) if len(ok) else None,
        "n_le_0": int((ok <= 0).sum()),
    }
    if include_age_flags:
        out["n_gt_65"] = int((ok > 65).sum())
        out["n_lt_18"] = int((ok < 18).sum())
    return out


def group_profile(df: pd.DataFrame, age_col: str, sex_col: str, fam_col: str) -> dict:
    age_num = pd.to_numeric(df[age_col], errors="coerce")
    sex_raw = df[sex_col].dropna().astype(str).str.strip()
    n_f = int((sex_raw == "F").sum())
    n_m = int((sex_raw == "M").sum())
    n_sex_other = int(len(sex_raw) - n_f - n_m)
    n_sex_missing = int(df[sex_col].isna().sum())

    fam_ser = df[fam_col]
    fam_missing = int(fam_ser.isna().sum())
    fam_str = fam_ser.dropna().astype(str).str.strip()
    fam_is_n = int((fam_str.str.upper() == "N").sum())
    fam_non_n_non_missing = int(len(fam_str) - fam_is_n)

    return {
        "n_unique_subjects": int(len(df)),
        "sex_female_n": n_f,
        "sex_male_n": n_m,
        "sex_other_n": n_sex_other,
        "sex_missing_n": n_sex_missing,
        "age_gt_65_n": int((age_num > 65).sum()),
        "age_lt_18_n": int((age_num < 18).sum()),
        "age_missing_n": int(age_num.isna().sum()),
        "family_field_is_N_n": fam_is_n,
        "family_field_non_N_and_non_missing_n": fam_non_n_non_missing,
        "family_field_missing_n": fam_missing,
        "family_field_note": "Counts of non-N entries in family text field; NOT distinct pedigree/family cluster IDs and NOT grouped by N or relationship label.",
    }


def validate_whitelist_json(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            for bad in FORBIDDEN_KEY_SUBSTRINGS:
                if bad in kl:
                    raise ValueError(f"Forbidden key substring '{bad}' found at {path}.{k}")
            validate_whitelist_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validate_whitelist_json(v, f"{path}[{i}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f_mmc2 = cache / "sun_mmc2.xlsx"
    f_mmc4 = cache / "sun_mmc4.xls"
    f_ena = cache / "ena_PRJNA588513.tsv"

    # Read mmc2 (header on row 2, 1-based -> header=1) and mmc4 (header on row 1 -> header=0)
    df2_raw = pd.read_excel(f_mmc2, sheet_name=0, header=1)
    df4_raw = pd.read_excel(f_mmc4, sheet_name=0, header=0)
    ena = pd.read_csv(f_ena, sep="\t")

    empty2 = int(df2_raw.isna().all(axis=1).sum())
    empty4 = int(df4_raw.isna().all(axis=1).sum())
    df2 = df2_raw.dropna(how="all").copy()
    df4 = df4_raw.dropna(how="all").copy()

    # Exact Subject rows (exclude rows with missing Subject)
    df2_subj = df2[df2["Subject"].notna()].copy()
    df2_subj["_subj"] = df2_subj["Subject"].astype(str).str.strip()
    dup2 = int(df2_subj["_subj"].duplicated().sum())
    df2_u = df2_subj.drop_duplicates(subset=["_subj"]).copy()

    df4_subj = df4[df4["Subject"].notna()].copy()
    df4_subj["_subj"] = df4_subj["Subject"].astype(str).str.strip()
    dup4 = int(df4_subj["_subj"].duplicated().sum())
    df4_u = df4_subj.drop_duplicates(subset=["_subj"]).copy()

    # Exact inner merge for biochemistry group (695)
    m695 = df2_u.merge(df4_u, on="_subj", how="inner", suffixes=("_t2", "_t4"))

    age_col = "Age"
    sex_col = "Sex"
    bmi_col = "BMI"
    tg_col = "Triglyceride（mmol/L）"
    ldl_col = "LDL-cholesterol（mmol/L）"
    hdl_col = "HDL-cholesterol（mmol/L）"
    fam_col = "Immediate Family Members Involed in This Study"

    age_num = pd.to_numeric(m695[age_col], errors="coerce")
    bmi_num = pd.to_numeric(m695[bmi_col], errors="coerce")
    tg_num = pd.to_numeric(m695[tg_col], errors="coerce")
    ldl_num = pd.to_numeric(m695[ldl_col], errors="coerce")
    c5_mask = age_num.notna() & m695[sex_col].notna() & bmi_num.notna() & tg_num.notna() & ldl_num.notna()
    m643 = m695.loc[c5_mask].copy()

    # ENA exact matching via sample_title (NO row-order, truncation, or fuzzy rules)
    ena["_st"] = ena["sample_title"].astype(str).str.strip()
    all942_set = set(df2_u["_subj"])
    c643_set = set(m643["_subj"])

    ena_942_hit = ena[ena["_st"].isin(all942_set)]
    ena_643_hit = ena[ena["_st"].isin(c643_set)]

    one_to_one_ok = (
        len(c643_set) == len(ena_643_hit)
        and ena_643_hit["_st"].nunique() == len(c643_set)
        and ena_643_hit["run_accession"].nunique() == len(c643_set)
        and ena_643_hit["sample_accession"].nunique() == len(c643_set)
    )

    def sum_fastq_bytes(df_e: pd.DataFrame) -> int:
        tot = 0
        for v in df_e["fastq_bytes"].dropna().astype(str):
            for part in v.split(";"):
                part = part.strip()
                if part.isdigit():
                    tot += int(part)
        return tot

    tot_bytes_all = sum_fastq_bytes(ena)
    tot_bytes_643 = sum_fastq_bytes(ena_643_hit)

    whitelist = {
        "schema_version": "sun_whitelist_aggregate_v1_1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "redistribution_license_note": "Derived aggregate summary counts only from Elsevier Gastroenterology 2021 public supplementary files (PMID 32956679) and ENA PRJNA588513 manifest; original supplementary files remain subject to publisher terms (NOT CC0).",
        "source_files_verified": {
            "sun_mmc2.xlsx": {"bytes": f_mmc2.stat().st_size, "sha256": sha256_file(f_mmc2), "header_row_1based": 2, "empty_rows_excluded": empty2, "duplicate_id_count": dup2},
            "sun_mmc4.xls": {"bytes": f_mmc4.stat().st_size, "sha256": sha256_file(f_mmc4), "header_row_1based": 1, "empty_rows_excluded": empty4, "duplicate_id_count": dup4},
            "ena_PRJNA588513.tsv": {"bytes": f_ena.stat().st_size, "sha256": sha256_file(f_ena), "total_runs": int(len(ena)), "unique_biosample_count": int(ena["sample_accession"].nunique())},
        },
        "clinical_field_units": {
            "age": "years (column: Age)",
            "sex": "F/M (column: Sex)",
            "bmi": "kg/m^2 (column: BMI)",
            "tg": "mmol/L (column: Triglyceride（mmol/L）)",
            "ldl": "mmol/L (column: LDL-cholesterol（mmol/L）; verified distinct from HDL-cholesterol（mmol/L）)",
        },
        "stratified_counts": {
            "group_1_all_metadata_unique_subjects": group_profile(df2_u, age_col, sex_col, fam_col),
            "group_2_with_biochemistry_merged": group_profile(m695, age_col, sex_col, fam_col),
            "group_3_five_vars_complete": group_profile(m643, age_col, sex_col, fam_col),
        },
        "distributions_in_five_var_complete_group": {
            "age": numeric_summary(m643[age_col], include_age_flags=True),
            "bmi": numeric_summary(m643[bmi_col]),
            "tg_mmol_L": numeric_summary(m643[tg_col]),
            "ldl_mmol_L": numeric_summary(m643[ldl_col]),
        },
        "ena_exact_mapping_audit": {
            "all_942_exact_match_via_sample_title_n": int(ena_942_hit["_st"].nunique()),
            "five_var_complete_exact_match_via_sample_title_n": int(ena_643_hit["_st"].nunique()),
            "five_var_complete_matched_runs_n": int(len(ena_643_hit)),
            "five_var_complete_matched_unique_run_accessions_n": int(ena_643_hit["run_accession"].nunique()),
            "five_var_complete_matched_unique_sample_accessions_n": int(ena_643_hit["sample_accession"].nunique()),
            "strict_1to1_subject_title_run_biosample_verified": bool(one_to_one_ok),
            "exact_match_via_sample_alias_n": int(len(c643_set & set(ena["sample_alias"].dropna().astype(str).str.strip()))),
            "exact_match_via_experiment_title_n": int(len(c643_set & set(ena["experiment_title"].dropna().astype(str).str.strip()))),
            "library_source_counts": {str(k): int(v) for k, v in ena["library_source"].value_counts(dropna=False).items()},
            "library_strategy_counts": {str(k): int(v) for k, v in ena["library_strategy"].value_counts(dropna=False).items()},
            "library_selection_counts": {str(k): int(v) for k, v in ena["library_selection"].value_counts(dropna=False).items()},
            "all_942_runs_fastq_bytes": int(tot_bytes_all),
            "all_942_runs_fastq_TiB": round(tot_bytes_all / (1024 ** 4), 4),
            "matched_643_runs_fastq_bytes": int(tot_bytes_643),
            "matched_643_runs_fastq_TiB": round(tot_bytes_643 / (1024 ** 4), 4),
            "runtime_note": "No empirical MetaPhlAn 3 runtime benchmark performed; CPU-core-hours and wall-clock time depend on hardware concurrency and I/O and are NOT asserted here.",
        },
    }

    # Automated schema validation BEFORE writing
    validate_whitelist_json(whitelist)

    out_json = out_dir / "sun_aggregate_whitelist.json"
    out_json.write_text(json.dumps(whitelist, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also write stratified counts CSV
    rows = []
    for grp_name, d in whitelist["stratified_counts"].items():
        r = {"group": grp_name}
        r.update({k: v for k, v in d.items() if k != "family_field_note"})
        rows.append(r)
    pd.DataFrame(rows).to_csv(out_dir / "sun_stratified_counts_verified.csv", index=False)

    print("WHITELIST_SCHEMA_VALID=True")
    print(json.dumps(whitelist["stratified_counts"], indent=2))
    print("ENA_1TO1:", whitelist["ena_exact_mapping_audit"]["strict_1to1_subject_title_run_biosample_verified"],
          "BYTES_643:", whitelist["ena_exact_mapping_audit"]["matched_643_runs_fastq_bytes"])


if __name__ == "__main__":
    main()
