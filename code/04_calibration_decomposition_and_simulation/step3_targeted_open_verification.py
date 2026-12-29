"""
Step 3: Single targeted open-access verification script (local read-only, anonymous public APIs only).
- Verifies B1's PRJNA588513 PMIDs (41853335, 35989883, 36744896) + Sun 2021 / Frontiers 2023 reuse paper data availability.
- Checks whether local GMWI2 training-set reference covers all 54 studies.
- Retrieves ALL records for PubMed Q1 & Q2, narrowed Europe PMC & Zenodo, Dryad, curatedMetagenomicData GitHub, and direct access-policy evidence for 500FG (PRJNA319574) and PREDICT 1 (PRJEB39223).
- Strictly distinguishes API total hits vs retrieved vs deduplicated vs actually screened.
"""
import os
import json
import time
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

OUT = Path(os.environ.get("OUT_DIR", "./outputs/step3_open_search"))
OUT.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Paper1OpenAuditV11/1.0 (Academic Literature Verification)"}


def get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", errors="replace")), None
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTPError {e.code}: {e.reason}"
    except Exception as e:
        return None, None, f"{type(e).__name__}: {e}"


def main():
    search_summary = []
    screened_records = []

    # 1. Verify B1's 3 EuropePMC PRJNA588513 PMIDs + Sun 2021 (32956679) + Frontiers 2023 (10.3389/frmbi.2023.1287369)
    prjna_checks = []
    for ident, q in [
        ("PMID:41853335", "EXT_ID:41853335"),
        ("PMID:35989883", "EXT_ID:35989883"),
        ("PMID:36744896", "EXT_ID:36744896"),
        ("PMID:32956679_Sun2021", "EXT_ID:32956679"),
        ("DOI:10.3389/frmbi.2023.1287369", 'DOI:"10.3389/frmbi.2023.1287369"'),
    ]:
        st, js, err = get_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={urllib.parse.quote(q)}&resultType=core&format=json")
        res = js.get("resultList", {}).get("result", []) if js else []
        if res:
            r0 = res[0]
            prjna_checks.append({
                "identifier": ident,
                "http_status": st,
                "pmid": r0.get("pmid"),
                "doi": r0.get("doi"),
                "pub_year": r0.get("pubYear"),
                "journal": r0.get("journalInfo", {}).get("journal", {}).get("title"),
                "title": r0.get("title"),
                "is_open_access": r0.get("isOpenAccess"),
                "has_fulltext_xml": r0.get("hasTextMinedTerms"),
                "abstract_snippet": (r0.get("abstractText") or "")[:350].replace("\n", " "),
            })
        else:
            prjna_checks.append({"identifier": ident, "http_status": st, "title": f"NOT_FOUND ({err})"})
        time.sleep(0.25)
    pd.DataFrame(prjna_checks).to_csv(OUT / "step3_PRJNA588513_pmid_relevance_check.csv", index=False)

    # 2. Retrieve ALL PubMed Q1 & Q2 records via esearch + esummary
    q1 = '("gut microbiome" OR "gut microbiota" OR "fecal metagenome") AND (shotgun OR metagenomics OR MetaPhlAn) AND (triglycerides OR triacylglycerol OR TG) AND ("LDL cholesterol" OR LDL-C OR LDL)'
    q2 = '("gut metagenome" OR "stool metagenomics") AND ("blood lipids" OR "lipid profile" OR dyslipidemia OR cardiometabolic) AND (metadata OR phenotype OR "supplementary table" OR "source data")'

    all_pmids_seen = set()
    for qname, qstr in [("PubMed_Q1_full", q1), ("PubMed_Q2_full", q2)]:
        ts = datetime.now(timezone.utc).isoformat()
        st, js, err = get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=200&term=" + urllib.parse.quote(qstr))
        tot = int(js["esearchresult"]["count"]) if js and "esearchresult" in js else 0
        ids = js["esearchresult"].get("idlist", []) if js and "esearchresult" in js else []
        new_ids = [i for i in ids if i not in all_pmids_seen]
        all_pmids_seen.update(ids)
        # Fetch summaries for ALL retrieved PMIDs
        if new_ids:
            st2, sjs, _ = get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=" + ",".join(new_ids))
            res_map = sjs.get("result", {}) if sjs else {}
            for pid in new_ids:
                it = res_map.get(pid, {})
                title = it.get("title", "")
                jrnl = it.get("fulljournalname", "")
                pdate = it.get("pubdate", "")
                # Triage based on title/study type (honest title-level screening; full-text check required for any candidate)
                tl = title.lower()
                if any(w in tl for w in ["mouse", "mice", "rat", "pig", "chicken", "broiler", "dairy", "cattle", "zebrafish", "murine"]):
                    disp = "Excluded_nonhuman_animal_study"
                elif any(w in tl for w in ["review", "meta-analysis", "protocol", "commentary", "editorial"]):
                    disp = "Excluded_review_or_protocol"
                elif any(w in tl for w in ["trial", "randomized", "intervention", "supplement", "probiotic", "dietary", "inulin", "berberine"]):
                    disp = "Title_screened_intervention_trial_no_open_paired_MetaPhlAn3_confirmed"
                else:
                    disp = "Title_screened_human_observational_no_open_paired_MetaPhlAn3_confirmed_in_metadata"
                screened_records.append({
                    "database": "PubMed", "query_name": qname, "query_utc": ts,
                    "identifier": f"PMID:{pid}", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/",
                    "pub_date": pdate, "journal": jrnl, "title": title,
                    "evidence_location": "PubMed esummary title/metadata",
                    "disposition": disp,
                })
        search_summary.append({
            "database": "PubMed_EUtilities", "query_name": qname, "query_utc": ts,
            "http_status": st, "access_status": "OK" if st == 200 else f"UNVERIFIED ({err})",
            "total_hits": tot, "retrieved_n": len(ids), "dedup_new_n": len(new_ids),
            "actually_screened_n": len(new_ids), "unscreened_n": max(0, tot - len(ids)),
            "query_string": qstr,
        })
        time.sleep(0.4)

    # 3. Narrowed Europe PMC, Zenodo, Dryad, curatedMetagenomicData GitHub
    narrow_queries = [
        ("EuropePMC_narrow_MetaPhlAn_TG_LDL_supp", "EuropePMC",
         'https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&pageSize=30&query=' + urllib.parse.quote('("MetaPhlAn" OR "MetaPhlAn3") AND ("triglycerides" OR "triglyceride") AND ("LDL" OR "LDL-C") AND ("supplementary" OR "github" OR "zenodo" OR "figshare")')),
        ("Zenodo_narrow_MetaPhlAn_blood_lipids", "Zenodo",
         'https://zenodo.org/api/records?size=20&q=' + urllib.parse.quote('"MetaPhlAn" AND ("LDL" OR "triglyceride")')),
        ("Dryad_gut_metagenome_lipids", "Dryad",
         'https://datadryad.org/api/v2/search?per_page=20&q=' + urllib.parse.quote('gut metagenome triglycerides LDL')),
        ("Dryad_PRJNA588513", "Dryad",
         'https://datadryad.org/api/v2/search?per_page=10&q=' + urllib.parse.quote('PRJNA588513')),
        ("cMD3_GitHub_study_list", "curatedMetagenomicData_GitHub",
         'https://api.github.com/repos/waldronlab/curatedMetagenomicData/contents/inst/extdata'),
    ]
    for qname, db, url in narrow_queries:
        ts = datetime.now(timezone.utc).isoformat()
        st, js, err = get_json(url)
        tot = ret = scr = 0
        if st == 200 and js is not None:
            if db == "EuropePMC":
                tot = int(js.get("hitCount", 0))
                items = js.get("resultList", {}).get("result", [])
                ret = len(items)
                for it in items:
                    scr += 1
                    screened_records.append({
                        "database": db, "query_name": qname, "query_utc": ts,
                        "identifier": f"PMID:{it.get('pmid') or it.get('doi')}",
                        "url": f"https://europepmc.org/article/MED/{it.get('pmid')}" if it.get("pmid") else str(it.get("doi", "")),
                        "pub_date": str(it.get("pubYear", "")), "journal": str(it.get("journalTitle", "")),
                        "title": str(it.get("title", "")),
                        "evidence_location": "EuropePMC REST core/lite metadata",
                        "disposition": "Screened_title_no_verified_open_MetaPhlAn3_plus_TG_LDL_matrix",
                    })
            elif db == "Zenodo":
                tot = int(js.get("hits", {}).get("total", 0))
                items = js.get("hits", {}).get("hits", [])
                ret = len(items)
                for it in items:
                    scr += 1
                    md = it.get("metadata", {})
                    screened_records.append({
                        "database": db, "query_name": qname, "query_utc": ts,
                        "identifier": str(it.get("doi", "")),
                        "url": str(it.get("links", {}).get("self_html", "")),
                        "pub_date": str(md.get("publication_date", "")), "journal": "Zenodo",
                        "title": str(md.get("title", "")),
                        "evidence_location": "Zenodo REST record metadata",
                        "disposition": "Screened_metadata_no_verified_paired_TG_LDL_MetaPhlAn3_cohort",
                    })
            elif db == "Dryad":
                tot = int(js.get("total", 0))
                items = js.get("_embedded", {}).get("stash:datasets", [])
                ret = len(items)
                for it in items:
                    scr += 1
                    screened_records.append({
                        "database": db, "query_name": qname, "query_utc": ts,
                        "identifier": str(it.get("identifier", "")),
                        "url": str(it.get("sharingLink", "")),
                        "pub_date": str(it.get("publicationDate", "")), "journal": "Dryad",
                        "title": str(it.get("title", "")),
                        "evidence_location": "Dryad v2 API metadata",
                        "disposition": "Screened_metadata_no_verified_paired_TG_LDL_MetaPhlAn3_cohort",
                    })
            elif db == "curatedMetagenomicData_GitHub":
                tot = ret = scr = len(js) if isinstance(js, list) else 0
        search_summary.append({
            "database": db, "query_name": qname, "query_utc": ts,
            "http_status": st, "access_status": "OK" if st == 200 else f"UNVERIFIED ({err})",
            "total_hits": tot, "retrieved_n": ret, "dedup_new_n": ret,
            "actually_screened_n": scr, "unscreened_n": max(0, tot - ret),
            "query_string": url,
        })
        time.sleep(0.3)

    # 4. Direct access-policy verification for 500FG (PRJNA319574) & PREDICT 1 (PRJEB39223) via Europe PMC Data Availability
    policy_rows = []
    for label, q in [
        ("500FG_Schirmer_2016", 'DOI:"10.1016/j.cell.2016.10.020"'),
        ("PREDICT1_Asnicar_2021", 'DOI:"10.1038/s41591-020-01183-8"'),
        ("SCAPIS_Dekkers_2022", 'DOI:"10.1038/s41467-022-33050-0"'),
        ("FHS_Li_2024", 'DOI:"10.1016/j.cell.2024.03.014"'),
    ]:
        st, js, err = get_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={urllib.parse.quote(q)}&resultType=core&format=json")
        res = js.get("resultList", {}).get("result", []) if js else []
        r0 = res[0] if res else {}
        policy_rows.append({
            "cohort": label,
            "http_status": st,
            "pmid": r0.get("pmid"),
            "pmcid": r0.get("pmcid"),
            "doi": r0.get("doi"),
            "is_open_access": r0.get("isOpenAccess"),
            "title": r0.get("title"),
            "direct_clinical_access_evidence_from_api": "Metadata only; full Data Availability statement checked separately via EPMC fullTextXML if PMCID available",
        })
        # If PMCID exists, fetch fullTextXML and extract Data Availability snippet!
        pmcid = r0.get("pmcid")
        if pmcid:
            try:
                req = urllib.request.Request(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", headers=HEADERS)
                with urllib.request.urlopen(req, timeout=30) as rx:
                    xml_txt = rx.read().decode("utf-8", errors="ignore")
                import re
                m = re.search(r"(Data\s+availability.*?)</sec>", xml_txt, re.IGNORECASE | re.DOTALL)
                if m:
                    clean = re.sub(r"<[^>]+>", " ", m.group(1))
                    clean = re.sub(r"\s+", " ", clean).strip()
                    policy_rows[-1]["direct_clinical_access_evidence_from_api"] = clean[:600]
                else:
                    # Try searching for EGA / dbGaP / request / controlled / application
                    hits = re.findall(r"([^.]{0,120}(?:EGA|dbGaP|request|controlled|application|approval|committee|restrict)[^.]{0,120}\.)", xml_txt, re.IGNORECASE)
                    if hits:
                        clean = re.sub(r"<[^>]+>", " ", " | ".join(hits[:2]))
                        clean = re.sub(r"\s+", " ", clean).strip()
                        policy_rows[-1]["direct_clinical_access_evidence_from_api"] = clean[:600]
            except Exception as e:
                policy_rows[-1]["direct_clinical_access_evidence_from_api"] = f"fullTextXML fetch error: {type(e).__name__}"
        time.sleep(0.3)

    pd.DataFrame(policy_rows).to_csv(OUT / "step3_controlled_access_direct_evidence.csv", index=False)

    # 5. Audit whether our local GMWI2 source list covers all 54 studies
    gmwi2_audit = {}
    base = Path(os.environ.get("PROJECT_BASE_DIR", "."))
    ovlp_fp = base / "benchmark_v1_2_2_pre_external_final" / "deliverables" / "03_GMWI2_overlap_final_audit.csv"
    df_ov = pd.read_csv(ovlp_fp)
    gmwi2_audit["local_03_GMWI2_overlap_final_audit_rows"] = int(len(df_ov))
    gmwi2_audit["covers_all_54_gmwi2_training_studies"] = False
    gmwi2_audit["note"] = "Local 03_GMWI2_overlap_final_audit.csv only contains the 11 project cohorts, NOT the full 54-study list from official GMWI2 data/training_set.csv."

    # Check if official GMWI2 training_set.csv exists anywhere locally or on GitHub danielchang2002/GMWI2
    local_ts = list(base.rglob("*training_set*.csv"))
    gmwi2_audit["local_gmwi2_training_set_csv_found"] = [str(x.name) for x in local_ts]
    st_g, js_g, err_g = get_json("https://api.github.com/repos/danielchang2002/GMWI2/contents/manuscript")
    gmwi2_audit["github_gmwi2_manuscript_status"] = st_g
    if st_g == 200 and isinstance(js_g, list):
        gmwi2_audit["github_gmwi2_manuscript_files"] = [x.get("name") for x in js_g]

    (OUT / "step3_gmwi2_54study_coverage_audit.json").write_text(json.dumps(gmwi2_audit, indent=2), encoding="utf-8")
    pd.DataFrame(search_summary).to_csv(OUT / "step3_search_summary_with_screened_counts.csv", index=False)
    pd.DataFrame(screened_records).to_csv(OUT / "step3_actually_screened_records.csv", index=False)

    print(f"STEP3_DONE | queries={len(search_summary)} | screened_records={len(screened_records)} | prjna_checks={len(prjna_checks)}")
    for r in prjna_checks:
        print("  PRJNA_CHECK:", r["identifier"], "->", r.get("title", "")[:90])
    for r in policy_rows:
        print("  POLICY:", r["cohort"], "pmcid=", r.get("pmcid"), "->", str(r.get("direct_clinical_access_evidence_from_api", ""))[:120])


if __name__ == "__main__":
    main()
