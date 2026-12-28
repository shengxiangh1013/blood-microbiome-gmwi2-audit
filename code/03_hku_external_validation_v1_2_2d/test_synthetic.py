"""Standalone synthetic regression. No real HKU input argument or lookup."""
from hku_check import ROOT,prepare,core,OFFICIAL,_record_run,verify,reserve,formal
import tempfile, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr
if not __debug__: raise RuntimeError("Run tests without -O")
def fixture(d,unknown):
    rng=np.random.default_rng(220122)
    ids=["R0131","R0414"]+[f"R{i:04}" for i in range(1001,1283)]
    age=rng.integers(40,65,284)
    age[1]=39
    age[2:8]=65
    aht=np.zeros(284,int)
    aht[10:53]=1
    prim=pd.DataFrame({"300 Cohort":ids,"Age":age,"Sex (F=1, M=0)":rng.permutation([0]*140+[1]*144),
         "BMI":rng.uniform(16,32,284),"Anti-hypertensive Agents (Yes=1,No=0)":aht,
         "Statins (Yes=1,No=0)":np.arange(284)<24,
         "Use of any lipid-lowering medication (Yes=1,No=0)":np.arange(284)<27})
    for c in prim.columns[-2:]: prim[c]=prim[c].astype(int)
    prim.insert(6,"Other Lipid Lowering Agents (Yes=1;No=0)",((np.arange(284)>=24)&(np.arange(284)<27)).astype(int))
    bio=pd.DataFrame({"300 Cohort":ids,"Triglyceride (mmol/L)":rng.uniform(.3,4,284),
                      "LDL Cholesterol (mmol/L)":rng.uniform(1,4,284)})
    prim.to_csv(d/'Primary_data.csv',index=False)
    bio.sample(frac=1,random_state=23).to_csv(d/'Blood_stool_biomarkers.csv',index=False)
    cols=["R0131LFL-DNA"]+[i+"-SYN-DNA" for i in ids[1:]]+[f"R{i:04}-SYN-DNA" for i in range(8000,8059)]
    m=pd.read_csv(ROOT/"feature_map.csv")
    taxa=m.loc[m.exact_match,"gmwi2_feature"].tolist()+["k__Syn|s__A","k__Syn|s__A|t__B"]
    vals=rng.uniform(.01,.5,(len(taxa),343))*(rng.random((len(taxa),343))>.42)
    vals[0,:3]=[.0009,.0010,.0011]
    vals[-2,:]=.3
    vals[-1,:]=90
    for i in range(871-len(taxa)): taxa.append(f"k__Syn|g__Mock{i}")
    vals=np.vstack([vals,np.zeros((871-len(vals),343))])
    if unknown:
        vals=np.vstack([np.full(343,20.),vals])
        taxa=["UNKNOWN"]+taxa
    mat=pd.DataFrame(vals,columns=cols)
    mat.insert(0,"clade_name",taxa)
    path=d/'metaphlan3_res.tsv'
    with path.open('w',encoding='utf8',newline='') as f:
        f.write("#mpa_v30_CHOCOPhlAn_201901\n")
        mat.to_csv(f,sep='\t',index=False)
    return {p.name:core.sha256_file(p) for p in d.iterdir()},prim,bio
def fail(fn,exc,token=''):
    try: fn()
    except exc as e:
        assert token in str(e),str(e)
        return
    raise AssertionError('Expected failure: '+token)
def check_reference(d,prepared,unknown,z,exp,cal):
    log=[]
    clin,mat,cols=core.load_and_match_hku_tables(d,log)
    out=core.compute_official_gmwi2_and_shannon(mat,cols,ROOT/OFFICIAL,log)
    # Independently implement the weighted targets, entropy and clinical transforms.
    m=pd.read_csv(ROOT/'feature_map.csv')
    w=m.set_index('gmwi2_feature').weight
    a=mat.set_index("clade_name")[cols]
    pres=a.reindex(w.index,fill_value=0).to_numpy().T/(80 if unknown else 100)>1e-5
    y=pres@w.values
    pos=pres@w.clip(lower=0).values
    neg=pres@(-w.clip(upper=0)).values
    sp=a.loc[[t.split('|')[-1].startswith("s__") for t in a.index]].to_numpy()
    sh=np.array([sum(-v*np.log(v) for v in x/x.sum() if v>0) for x in sp.T])
    expected=[y,pos,neg,sh]
    diffs=[float(np.max(abs(ref-out[name].to_numpy()))) for ref,name in zip(expected,
          ["GMWI2_v1_2","GMWI2_S_pos_v1_2","GMWI2_S_neg_v1_2","Shannon_v1_2"])]
    assert max(diffs)<1e-10 and (pos>=0).all() and (neg>=0).all()
    assert pres[0,0]==unknown and pres[1,0]==unknown and pres[2,0]
    b=prepared[0]["primary"]["Primary_TG_LDL_5Cohorts"]
    bio=pd.read_csv(d/'Blood_stool_biomarkers.csv').set_index("300 Cohort").loc[clin.cand_id]
    x=np.column_stack([np.zeros(284),1-clin["Sex (F=1, M=0)"],clin.BMI,np.log1p(bio.iloc[:,0]),bio.iloc[:,1]])
    p=b["preproc_M2"]
    xx=(np.maximum(p["winsor_lo"],np.minimum(p['winsor_hi'],x))-p["mean"])/p["std"]
    pred=xx@b["C1_M2"]["coef"]+b["C1_M2"]["intercept_zeroshot"]
    assert abs(spearmanr(y,pred).statistic-z.C1_M2_rho.iloc[0])<1e-12
    assert abs(np.mean((y-pred)**2)**.5-z.C1_M2_RMSE.iloc[0])<1e-12
    assert z.n.tolist()==[284,241,283,240,283,260,257,284]
    assert len(cal)==100 and len(exp)==8 and (exp.n==284).all()
    assert (cal.n_test==cal.n-cal.k).all()
    assert np.allclose(cal.ref_rmse_mean-cal.new_rmse_mean,cal.gain_mean_1000rep)
    assert (cal.nested_boot_mean_gain_ci_lo.notna()==(cal.k==20)).all()
    assert not cal.duplicated(["tag","k","comparison"]).any()
    for field in ["C1M2_vs_A2M2_delta_","C1M2_vs_C1M1_delta_"]:
        for metric in ["RMSE","raw_R2","rho","cen_R2"]:
            assert (z[field+metric+"_ci_lo"]<=z[field+metric+"_ci_hi"]).all()
    for _,grp in exp.groupby("panel"):
        for f in ["C1_M2_rho","lipid_delta_rho"]:
            assert abs(grp[f].iloc[0]-grp[f].iloc[1]-grp[f].iloc[3])<1e-12
    return diffs
def main():
    t=time.monotonic()
    prepared=prepare()
    summary={"mode":"SYNTHETIC_ONLY","real_HKU_data_accessed":False,"n_boot":core.N_BOOT_ZEROSHOT,
             "n_rep":core.N_REP_CAL,"nested":[core.B_OUTER_K20,core.M_INNER_K20]}
    run=ROOT/"synthetic_evidence"
    run.mkdir(exist_ok=True)
    for unknown in (False,True):
        name='with_UNKNOWN' if unknown else 'no_UNKNOWN'
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            d=tmp/'generated'
            d.mkdir()
            hashes,_,_=fixture(d,unknown)
            assert all(hashes[k]!=prepared[2][k] for k in hashes)
            out=tmp/'results'
            print('Running',name,flush=True)
            state=_record_run(d,out,'SYNTHETIC_ONLY',prepared,hashes)
            z,exp,cal=[pd.read_csv(out/('hku_'+k+'_results.csv')) for k in ['zeroshot','exploratory_endpoints','fewshot_calibration']]
            diffs=check_reference(d,prepared,unknown,z,exp,cal)
            assert state['status']=='COMPLETE'
            fail(lambda:reserve(out,'test'),FileExistsError)
            summary[name]=dict(state=state,max_abs_diff_independent_GMWI2_pos_neg_Shannon=diffs)
            dest=run/name
            dest.mkdir(exist_ok=True)
            for p in out.iterdir(): (dest/p.name).write_bytes(p.read_bytes())
            print(name, 'PASS',diffs,flush=True)
    summary['seconds']=time.monotonic()-t
    (run/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=="__main__": main()

