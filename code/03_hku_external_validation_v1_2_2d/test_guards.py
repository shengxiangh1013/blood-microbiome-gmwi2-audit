from test_synthetic import *
from hku_check import PIN, _record_run
from unittest.mock import patch
if not __debug__: raise RuntimeError("Run tests without -O")
p=prepare()
tests=[]
def ok(tag): tests.append(tag)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    d=root/'generated'
    d.mkdir()
    h,prim,bio=fixture(d,False)
    orig=prim.copy()
    pp=d/'Primary_data.csv'
    bp=d/'Blood_stool_biomarkers.csv'
    loader=lambda:core.load_and_match_hku_tables(d,[])
    clin,mat,cols=loader()
    gm=lambda x:core.compute_official_gmwi2_and_shannon(x,cols,ROOT/OFFICIAL,[])
    prim.iloc[1,0]=prim.iloc[0,0]
    prim.to_csv(pp,index=False)
    fail(loader,ValueError,"Duplicate subject")
    ok('E1 duplicate ID')
    orig.to_csv(pp,index=False)
    fail(lambda:gm(pd.concat([mat,mat.iloc[:1]])),ValueError,"Duplicate taxonomy")
    ok('E2 duplicate taxonomy')
    bio.iloc[:-1].to_csv(bp,index=False)
    fail(loader,ValueError,'Cross-table')
    ok("E3 missing ID")
    bio.to_csv(bp,index=False)
    for v in [2,'unknown']:
        a=orig.copy()
        a[a.columns[2]]=a.iloc[:,2].astype(object)
        a.iloc[0,2]=v
        a.to_csv(pp,index=False)
        fail(loader,ValueError)
        ok("E4 invalid sex "+str(v))
    orig.to_csv(pp,index=False)
    mf=ROOT/'02_complete_frozen_model_manifest.json'
    broken=json.loads(mf.read_text('utf8'))
    next(iter(broken['primary_endpoint_GMWI2_v1_2_reused_untouched'].values()))['verified_sha256']='0'*64
    fake=root/'broken.json'
    fake.write_text(json.dumps(broken))
    fail(lambda:core.verify_and_load_all_frozen_models(fake,ROOT/'03_exploratory_frozen_models'),ValueError,"SHA-256")
    ok('E5 model sha mismatch')
    x=mat.copy()
    x.loc[x.clade_name.str.contains(r'\|s__'),cols[0]]=0
    assert np.isnan(gm(x).Shannon_v1_2.iloc[0])
    ok("E6 zero species Shannon undefined")
    assert np.isnan(core.safe_spearman(np.ones(7),np.arange(7))) and np.isnan(core.safe_spearman(np.arange(7),np.ones(7)))
    ok('E7 constant correlation undefined')
    for f in [OFFICIAL,*h]:
        folder=ROOT if f==OFFICIAL else d
        fail(lambda:verify(folder,{f:'0'*64}),ValueError,'SHA-256')
        ok('wrong digest '+f)
    with patch.object(core,'_evaluate',side_effect=AssertionError('opened before verify')):
        fail(lambda:_record_run(d,root/'stop','SYNTHETIC_ONLY',p,p[2]),ValueError,'SHA-256')
    assert json.loads((root/'stop'/'ONE_SHOT_RUN_STATE.json').read_text())['status']=='FAILED_REVIEW_REQUIRED'
    ok('reject nonfrozen hashes before parsing and keep failure state')
    fail(lambda:reserve(root/'stop','retry'),FileExistsError)
    ok('repeat after failure blocked')
    fail(lambda:formal(d,None),ValueError,'approval')
    ok('no approval blocked')
    fail(lambda:formal(d,fake),ValueError,'approval')
    ok('incomplete record blocked')
    a=orig.copy()
    a.iloc[[1,10],4]=[1,0]
    a.to_csv(pp,index=False)
    files={name:core.sha256_file(d/name) for name in h}
    with patch.object(core,'compute_official_gmwi2_and_shannon',side_effect=AssertionError('outcomes reached')):
        fail(lambda:_record_run(d,root/'badcount','SYNTHETIC_ONLY',p,files),ValueError,"subset counts")
    ok('original 241 vs 240 defect blocked before scoring')
    x=mat.copy()
    x.iloc[0,0]='k__mock|g__missing'
    fail(lambda:gm(x),ValueError,'taxonomy mismatch')
    ok('missing nonzero taxon')
    x=mat.copy()
    x.loc[0,cols[0]]=np.nan
    fail(lambda:gm(x),ValueError,'Invalid abundance')
    ok('missing abundance')
    x.loc[0,cols[0]]=-1
    fail(lambda:gm(x),ValueError,'Invalid abundance')
    ok('negative abundance')
    x=mat.copy()
    x.loc[len(x)]=['UNKNOWN']+[100.]*343
    assert gm(x).GMWI2_v1_2.isna().all()
    ok('zero denominator')
    vals=core.encode_age_senior(pd.Series([64,65,66,None]))
    assert vals.iloc[:3].tolist()==[0,0,1] and np.isnan(vals.iloc[3])
    ok('age boundary')
    params=p[0]['primary']['Primary_TG_LDL_5Cohorts']['preproc_M1']
    assert np.allclose(core.transform_frozen(np.full((1,3),np.nan),params),core.transform_frozen(np.array([params['median']]),params))
    ok('imputation unit test')
print(json.dumps(dict(passed=len(tests),cases=tests),indent=2))

