"""HKU v1.2.2d candidate. No raw input access in default mode."""
import sys, json, argparse, platform, hashlib
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
if (ROOT/'_runtime').is_dir():
    sys.path.insert(0,str(ROOT/'_runtime'))
import numpy, scipy, pandas, joblib, sklearn
import hku_core as core

FROZEN="02_complete_frozen_model_manifest.json"
INPUT="02_HKU_frozen_input_manifest.json"
OFFICIAL="GMWI2_model.joblib"
PIN={FROZEN:"11de2ece92ed3d1ee4299a07785c2c5a13033f6776112f85955e4452680aceb1",
     INPUT:"d85ff145f564f3d2eaf3d2e69d4fea7c4518927b6d7dbcdad0f50b0a1b2a0ec4",
     OFFICIAL:"5db7e708f984f4d167e90a52bd83e9f09df302745bea527348f43791214646a3",
     "feature_map.csv":"e73c22787f109516e20a6edf41ee2e4f2f8a9bf67a56814c116b13e698d375f8",
     "hku_core.py":"db9fe2ea6efa4701ae420d71336bee205e46b80f6aa9e17e777d82468bd4c4e9"}
def verify(folder,expected):
    for name,digest in expected.items():
        if core.sha256_file(folder/name)!=digest:
            raise ValueError("SHA-256 mismatch: "+name)
def prepare():
    verify(ROOT,PIN)
    config=json.loads((ROOT/INPUT).read_text('utf8'))
    model_manifest=json.loads((ROOT/FROZEN).read_text('utf8'))
    if config["frozen_models_manifest_ref"]!=model_manifest:
        raise ValueError('Model manifest disagreement')
    models=ROOT/"03_exploratory_frozen_models"
    _,loaded,rows=core.verify_and_load_all_frozen_models(ROOT/FROZEN,models)
    if len(rows)!=8 or len(set(r['joblib_file'] for r in rows))!=8:
        raise ValueError("Require eight distinct model bundles")
    if sklearn.__version__!='1.2.2':
        raise RuntimeError("Use scikit-learn 1.2.2 for the archived official estimator")
    raw=config["hku_source"]["expected_raw_file_sha256"]
    if set(raw)!={"Primary_data.csv","Blood_stool_biomarkers.csv","metaphlan3_res.tsv"}:
        raise ValueError("Expected exactly three source files")
    return loaded,rows,raw
def now():
    return datetime.now(timezone.utc).isoformat()
def reserve(out,mode):
    out.mkdir(exist_ok=False)
    state=dict(status='STARTED',mode=mode,start_utc=now(),python=platform.python_version(),
               versions={p.__name__:p.__version__ for p in (numpy,scipy,pandas,sklearn,joblib)},
               runner_sha256=core.sha256_file(Path(__file__)),pinned=PIN)
    commit(out,state)
    return state
def commit(out,state):
    tmp=out/'state.tmp'
    tmp.write_text(json.dumps(state,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(out/"ONE_SHOT_RUN_STATE.json")
def _record_run(data,out,mode,prepared,expected):
    loaded,rows,_=prepared
    state=reserve(out,mode)
    log=[mode]
    try:
        verify(data,expected)
        state["input_sha256"]=expected
        log.append("Three input hashes matched before parsing")
        result=core._evaluate(loaded,rows,data,ROOT/OFFICIAL,out,log)
        verify(data,expected)
        state.update(result, status='COMPLETE', result_hashes={p.name:core.sha256_file(p) for p in out.glob('*.csv')})
    except BaseException as err:
        state.update(status="FAILED_REVIEW_REQUIRED",error_type=type(err).__name__,message=str(err)[:300])
        raise
    finally:
        state["end_utc"]=now()
        commit(out,state)
        (out/'qc_and_execution.log').write_text('\n'.join(log)+'\n',encoding='utf8')
    return state

def validate_previous(folder,ack):
    expected="7088f4ecd10a715b03282b99438b5ec694219ab25ac33adc6dc65b4752a0b131"
    if ack.get("prior_failed_state_sha256")!=expected or folder.name!="engine_v122d":
        raise ValueError("Require incident-specific authorization and canonical engine directory")
    previous=folder.parent/"engine"/"HKU_FORMAL_ONCE"
    mark=folder.parent/"control"/"FORMAL_INVOCATION_STARTED.txt"
    if not mark.is_file() or core.sha256_file(previous/"ONE_SHOT_RUN_STATE.json")!=expected:
        raise ValueError("Missing or altered first-attempt evidence")
    if {x.name for x in previous.iterdir()}!={"ONE_SHOT_RUN_STATE.json","qc_and_execution.log","frozen_model_sha256_verification.csv"}:
        raise ValueError("Unexpected first-attempt artifacts")

def formal(data,record):
    # Administrative attestation, not a digital signature. Review original approvals separately.
    if not record or not data:
        raise ValueError("Require separate approval record and data directory")
    ack=json.loads(record.read_text('utf8'))
    for key in ['pi_approval_reference','reviewer_approval_reference','cross_paper_scope_reference']:
        if not isinstance(ack.get(key),str) or not ack[key].strip():
            raise ValueError('Missing written approval reference: '+key)
    if ack.get("approved_runner_sha256")!=core.sha256_file(Path(__file__)):
        raise ValueError("Approval does not identify this runner")
    # Incident-specific control. Keep the first failed attempt and its original lock intact.
    validate_previous(ROOT, ack)
    prepared=prepare()
    out=ROOT/'HKU_FORMAL_ONCE'
    return _record_run(data,out,'FORMAL_ONE_SHOT '+core.sha256_file(record),prepared,prepared[2])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['check','formal'],default='check')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--approval-record',type=Path)
    args=ap.parse_args()
    if args.mode=='check':
        prepare()
        print('PASS: internal manifests, engine, official model digest, weighted feature map and 8 frozen bundles. HKU files not opened.')
    else:
        print(formal(args.data,args.approval_record)['status'])

