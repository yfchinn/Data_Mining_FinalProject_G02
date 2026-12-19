"""Retrospective §8.2/§9 audit of immutable saved October 2011 predictions.
No fitting, tuning, calibration fitting, or threshold selection on test data.
Run from any directory: python audit.py --repo /path/to/pinned/checkout
"""
from pathlib import Path
import argparse, hashlib, json, math, platform, subprocess
import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "d30a0f3ccbdcae7eb1ff0a824ebe72ff869c3634"
TEST = pd.Timestamp("2011-10-31")
KEY = ["customer_id","snapshot_date"]
MAIN = "LightGBM"
MODELS = {
    MAIN: "outputs/lightgbm/test_proposed_no_activity_change",
    "CatBoost_raw": "outputs/baseline_catboost/test",
    "CatBoost_RFM": "outputs/baseline_catboost/test_rfm",
    "XGBoost_raw": "outputs/baseline_xgboost/test",
    "XGBoost_RFM": "outputs/baseline_xgboost/test_rfm",
    "RFM": "outputs/baseline_rfm/test",
    "Random": "outputs/baseline_random/test",
}
DEV = {
    MAIN: "outputs/lightgbm/development_proposed_no_activity_change",
    "CatBoost_RFM": "outputs/baseline_catboost/development_rfm_search",
    "XGBoost_RFM": "outputs/baseline_xgboost/development_rfm_search",
}
FEAT = "data/features/snapshot_features_proposed.parquet"
LABEL = "data/processed/snapshots_labels.parquet"
SHAP = "outputs/lightgbm/shap_proposed_no_activity_change"
FEATURES = ["recency_days","frequency","monetary","median_gap_days",
            "recency_over_median_gap", "orders_30d","orders_60d","orders_90d",
            "spend_30d","spend_60d","spend_90d"]
SC = ["shap_pp_"+f for f in FEATURES]
SEED = 20261219
def req(flag,msg):
    if not bool(flag):
        raise RuntimeError(msg)
def close(a,b,msg,atol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol,err_msg=msg)
def div(x,y):
    return x/y if y else np.nan
def ci(x):
    return np.quantile(x,[.025,.975])
def wilson(x,n):
    if n==0:return (np.nan,np.nan)
    z=1.959963984540054; p=x/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-w),min(1,c+w)
def k_for(n,b=.1):return math.ceil(b*n-1e-10)
def order(s,ids):return np.lexsort((np.asarray(ids,dtype=str),-np.asarray(s,dtype=float)))
def holm(p):
    p=np.asarray(p,float); ix=np.argsort(p); q=np.empty(len(p)); q[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))));return q
def stats(y,s,ids,b=.1):
    k=k_for(len(y),b); rank=order(s,ids); hits=y[rank[:k]].sum(); prev=y.mean()
    return dict(n=len(y),positives=int(y.sum()),k=k,hits=float(hits),positive_rate=prev,
        lift_at_10=div(hits/k,prev),average_precision=average_precision_score(y,s),
        roc_auc=roc_auc_score(y,s),precision_at_10=hits/k,recall_at_10=div(hits,y.sum()))
def main(args):
    root=args.repo.resolve(); out=args.out.resolve() if args.out else root/"analysis/case_study_error_analysis/results"
    out.mkdir(parents=True,exist_ok=True)
    (out/"SUCCESS").unlink(missing_ok=True)
    expected=json.loads((Path(__file__).parent/"source_blobs.json").read_text())
    hashes={}
    def load(p):
        filename=root/p; req(filename.is_file(),f"Missing source: {p}. Clone pinned repository; do not substitute another run.")
        data=filename.read_bytes()
        if filename.suffix==".parquet":
            sha=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
            req(sha==expected[p],f"Blob SHA mismatch: {p}; expected {expected[p]}, got {sha}")
        hashes[p]=hashlib.sha256(data).hexdigest()
        if filename.suffix==".parquet":
            d=pd.read_parquet(filename)
            req(d.customer_id.notna().all(),f"Missing customer ID in {p}")
            d["customer_id"]=d.customer_id.astype(str)
            if "snapshot_date" in d:
                d["snapshot_date"]=pd.to_datetime(d.snapshot_date)
                req(d[KEY].notna().all().all(),f"Missing key in {p}")
            return d
        if filename.suffix==".json":return json.loads(data)
        return pd.read_csv(filename)
    def write(name,x):
        pd.DataFrame(x).to_csv(out/(name+".csv"),index=False)
    print("1/7: validating frozen inputs",flush=True)
    f=load(FEAT); l=load(LABEL)
    req(not f.duplicated(KEY).any() and not l.duplicated(KEY).any(),"Duplicate snapshot keys")
    full=f.merge(l,on=KEY,validate="one_to_one",suffixes=("","_label"),how="outer",indicator=True)
    req((full._merge=="both").all(),"Feature-label key mismatch")
    req((full.repurchase_30d==full.repurchase_30d_label).all(),"Label mismatch")
    req((full.repurchase_30d==(full.target_order_count_30d>0).astype(int)).all(),"Outcome-count mismatch")
    req((full.label_window_start==full.snapshot_date+pd.Timedelta(days=1)).all(),"Invalid label start")
    req((full.label_window_end==full.snapshot_date+pd.Timedelta(days=30)).all(),"Invalid label end")
    req((full.repurchase_30d.isin([0,1])).all(),"Not binary")
    req(((full.orders_30d<=full.orders_60d)&(full.orders_60d<=full.orders_90d)&(full.orders_90d<=full.frequency)).all(),"Invalid nested order windows")
    req((full.recency_days>=0).all() and (full.frequency>=1).all(),"Invalid historical features")
    req((full.median_gap_days.isna()==full.recency_over_median_gap.isna()).all(),"Cadence missingness inconsistent")
    req((full.loc[full.frequency==1,"median_gap_days"].isna()).all(),"Single-order cadence must be missing")
    close(full.loc[full.median_gap_days.notna(),"recency_over_median_gap"],(full.recency_days/full.median_gap_days).dropna(),"Cadence ratio",1e-6)
    full=full.drop(columns=["_merge","repurchase_30d_label"]).sort_values(KEY).reset_index(drop=True)
    train=full[full.snapshot_date<TEST]; test=full[full.snapshot_date==TEST].copy().reset_index(drop=True)
    req(len(test)==5633 and test.repurchase_30d.sum()==1469 and len(train)==80667,"Test/refit census differs")
    req((train.label_window_end<=TEST).all(),"Post-cutoff training labels")
    settings=load(MODELS[MAIN]+"/settings.json")
    req(settings["features"]==FEATURES and settings["refit_rows"]==len(train) and settings["test_date"]==str(TEST.date()),"Model setting mismatch")
    shsettings=load(SHAP+"/settings.json")
    req(shsettings["model_output"]=="probability" and shsettings["features"]==FEATURES,"SHAP scale/features mismatch")
    y=test.repurchase_30d.to_numpy(int); ids=test.customer_id.to_numpy(str); n=len(y); k=k_for(n)
    checks=[]; scores={}; ranks={}; selections={}; overview=[]; budget=[]; cvrows=[]
    def align(d,base,path):
        req(not d.duplicated(KEY).any(),f"Duplicate prediction keys: {path}")
        req(len(d)==len(base),f"Wrong row count: {path}")
        d=base[KEY+["repurchase_30d"]].merge(d,on=KEY,validate="one_to_one",how="left",indicator=True)
        req((d._merge=="both").all() and d.y_score.notna().all(),f"Prediction keys missing: {path}")
        req((d.repurchase_30d==d.y_true).all(),f"Prediction labels mismatch: {path}")
        req(np.isfinite(d.y_score).all(),f"Nonfinite scores: {path}")
        return d
    for model,path in MODELS.items():
        p=load(path+"/predictions.parquet"); monthly=load(path+"/monthly_summary.csv")
        req(set(p.snapshot_date)=={TEST},f"Wrong test month {model}")
        groups=list(p.groupby("seed",dropna=False)) if model=="Random" else [(None,p)]
        if model=="Random":req(set(p.seed)==set(range(42,72)),"Random seed mismatch")
        re=[]; random_budgets=[]
        for seed,g in groups:
            a=align(g,test,path); s=a.y_score.to_numpy(float); ix=order(s,ids)
            rank=np.empty(n,int); rank[ix]=np.arange(1,n+1)
            if "rank" in a: req(np.array_equal(rank,a["rank"]),f"Rank parity failure: {model}")
            if model not in ("Random","RFM"): req(((s>=0)&(s<=1)).all(),"Invalid probability")
            m=stats(y,s,ids); re.append(m)
            for b in [.01,.05,.10,.20,.30]:
                kb=k_for(n,b); sel=ix[:kb]; hits=y[sel].sum()
                random_budgets.append(dict(model=model,budget=b,k=kb,hits=hits,
                    precision=hits/kb,recall=hits/y.sum(),lift=hits/kb/y.mean(),
                    observed_spend_share=div(test.target_spend_30d.iloc[sel].sum(),test.target_spend_30d.sum())))
            if model!="Random":
                scores[model]=s;ranks[model]=rank;selections[model]=rank<=k
        m=pd.DataFrame(re).mean().to_dict()
        for key in ["lift_at_10","average_precision","roc_auc","precision_at_10","recall_at_10"]:
            col=key+"_mean" if model=="Random" else key
            close(m[key],monthly[col].iloc[0],f"Metric parity failure: {model} {key}",1e-7)
        overview.append(dict(model=model,**m,meets_lift_2=m["lift_at_10"]>=2))
        budget+=pd.DataFrame(random_budgets).groupby(["model","budget"],as_index=False).mean(numeric_only=True).to_dict("records")
        checks.append(dict(input=model,rows=len(p),status="PASS",detail="exact IDs/labels, saved rank if present, all five monthly metrics"))
    write("model_metrics",overview); write("budget_sensitivity",budget)
    s=scores[MAIN]; sel=selections[MAIN]; rank=ranks[MAIN]
    test["p"]=s;test["rank"]=rank;test["selected"]=sel; test["y"]=y
    test["signed_error_pp"]=100*(y-s);test["absolute_error_pp"]=abs(test.signed_error_pp)
    test["decision"]=np.select([sel&(y==1),sel&(y==0),~sel&(y==1)],["TP","FP","FN"],default="TN")
    for model in scores:
        test["score_"+model]=scores[model]; test["rank_"+model]=ranks[model]
    sp=align(load(SHAP+"/contributions.parquet"),test,SHAP)
    close(sp.y_score,s,"SHAP exact saved score",1e-12)
    close(sp.absolute_error_pp,test.absolute_error_pp,"SHAP absolute error",1e-9)
    shap_resid=sp.base_probability_pp+sp[SC].sum(axis=1)-100*s
    req(shap_resid.abs().max()<1e-4,"Probability SHAP additivity failure")
    test=pd.concat([test,sp[["base_probability_pp"]+SC]],axis=1)
    worst=test.sort_values(["absolute_error_pp","customer_id"],ascending=[False,True]).head(3)
    ref=load(SHAP+"/largest_errors.csv"); ref["customer_id"]=ref.customer_id.astype(str)
    req(worst.customer_id.tolist()==ref.customer_id.tolist(),"Largest-error list mismatch")
    close(worst.absolute_error_pp,ref.absolute_error_pp,"Largest-error magnitude",1e-8)
    checks.append(dict(input="SHAP",status="PASS",rows=n,detail=f"Max additivity residual {shap_resid.abs().max():.3g} pp; top 3 match"))
    print("2/7: paired policy comparisons",flush=True)
    # Same observed population; policy swaps at the original global cutoff.
    transition=[]
    for model in scores:
        if model==MAIN:continue
        b=selections[model]; rescue=sel&~b; lost=b&~sel
        transition.append(dict(comparator=model,both_selected=int((sel&b).sum()),ours_only=int(rescue.sum()),
          baseline_only=int(lost.sum()),neither=int((~sel&~b).sum()),
          positive_rescues=int((rescue&(y==1)).sum()),positive_losses=int((lost&(y==1)).sum()),
          net_hits=int((rescue&(y==1)).sum()-(lost&(y==1)).sum()),
          negative_added=int((rescue&(y==0)).sum()),negative_removed=int((lost&(y==0)).sum()),
          jaccard=div((sel&b).sum(),(sel|b).sum())))
    write("paired_transitions",transition)
    # Bootstrap observed October customers using shared multinomial weights, re-rank replicated
    # copies at the original 10% budget. Weighted AP is tie-aware.
    rng=np.random.default_rng(SEED); names=list(scores); B=args.bootstrap
    sorted_ix={m:order(scores[m],ids) for m in names}
    groupends={m:np.r_[np.flatnonzero(np.diff(scores[m][sorted_ix[m]])!=0),n-1] for m in names}
    reps=np.empty((B,len(names),3))
    for i in range(B):
        w=rng.multinomial(n,np.full(n,1/n)); pos=np.dot(w,y); req(pos>0,"Degenerate bootstrap")
        for j,m in enumerate(names):
            ix=sorted_ix[m]; ww=w[ix]; yy=y[ix]; cw=ww.cumsum(); cp=(ww*yy).cumsum()
            z=np.searchsorted(cw,k); h=(cp[z-1] if z else 0)+(k-(cw[z-1] if z else 0))*yy[z]
            ends=groupends[m]; tp=cp[ends]; count=cw[ends]
            pr=np.divide(tp,count,out=np.zeros(len(tp),float),where=count>0)
            ap=np.dot(np.diff(np.r_[0,tp]),pr)/pos
            if i==0:
                close(ap,average_precision_score(y,scores[m],sample_weight=w),"Weighted AP parity",1e-12)
            reps[i,j]=[h/k/(pos/n),ap,h]
    boot=[]
    for j,m in enumerate(names):
        for t,metric in enumerate(["lift_at_10","average_precision","hits"]):
            lo,hi=ci(reps[:,j,t]); v=next(z for z in overview if z["model"]==m)[metric]
            boot.append(dict(comparison=m,metric=metric,estimate=v,ci_low=lo,ci_high=hi,kind="model"))
            if m!=MAIN:
                lo,hi=ci(reps[:,0,t]-reps[:,j,t]); v0=next(z for z in overview if z["model"]==MAIN)[metric]
                boot.append(dict(comparison=MAIN+" minus "+m,metric=metric,estimate=v0-v,ci_low=lo,ci_high=hi,kind="paired difference"))
    write("paired_bootstrap",boot)
    print("3/7: population slices and calibration",flush=True)
    # Thresholds domain-defined, except spend split set on pre-test snapshots.
    money_cut=float(train.monetary.quantile(.75))
    def segment(d):
        return {
          "recency":pd.cut(d.recency_days,[-np.inf,30,90,180,365,np.inf],labels=["0-30","30-90","90-180","180-365",">365"]).astype(str),
          "frequency":pd.cut(d.frequency,[0,1,4,np.inf],labels=["1","2-4","5+"]).astype(str),
          "recent_activity":np.where(d.orders_90d==0,"zero90","active90"),
          "cadence":np.where(d.median_gap_days.isna(),"unavailable",np.where(d.recency_over_median_gap<=1,"within typical gap","beyond typical gap")),
          "tenure":pd.cut(d.tenure_days,[-np.inf,90,365,np.inf],labels=["0-90","90-365",">365"]).astype(str),
          "country":np.where(d.is_uk==1,"UK","non-UK"),
          "spending":np.where(d.monetary>money_cut,"above refit Q3","at/below refit Q3"),
          "single_dormant":np.where((d.frequency==1)&(d.recency_days>365),"single order, >365 days","other"),
          "frequency_x_recency":np.char.add(np.where(d.frequency==1,"single/","repeat/"),np.asarray(pd.cut(d.recency_days,[-np.inf,90,365,np.inf],labels=["0-90","90-365",">365"]).astype(str),dtype=str))
        }
    def groupmetrics(d,masks,models):
        rs=[]
        for dim,vals in masks.items():
            vals=np.asarray(vals)
            for g in np.unique(vals):
                a=vals==g; yy=d.y.to_numpy()[a]; N=a.sum(); P=yy.sum(); neg=N-P
                for model in models:
                    ss=d["score_"+model].to_numpy()[a]; chosen=d["rank_"+model].to_numpy()[a]<=k_for(len(d))
                    tp=int((chosen&(yy==1)).sum()); fp=int((chosen&(yy==0)).sum()); fn=int(P-tp)
                    l,h=wilson(tp,P); fl,fh=wilson(fp,neg)
                    rs.append(dict(slice=dim,group=g,model=model,n=N,positives=P,negatives=neg,
                        base_rate=yy.mean(),mean_score=ss.mean(),selected=chosen.sum(),tp=tp,fp=fp,fn=fn,
                        recall=div(tp,P),recall_low=l,recall_high=h,fpr=div(fp,neg),fpr_low=fl,fpr_high=fh,
                        precision=div(tp,tp+fp),selection_rate=chosen.mean(),mean_signed_error_pp=100*(yy-ss).mean(),
                        mae_pp=100*abs(yy-ss).mean(),brier=np.mean((yy-ss)**2),
                        ap=average_precision_score(yy,ss) if len(np.unique(yy))==2 else np.nan,
                        lift_within_selected_group=div(div(tp,tp+fp),yy.mean())))
        return rs
    seg=segment(test); slice_rows=groupmetrics(test,seg,[MAIN,"CatBoost_RFM","XGBoost_RFM"])
    write("subgroups_global_policy",slice_rows)
    # Fixed-list paired slice inference: conditional on original global cutoff
    # (different estimand from reranked bootstrap above).
    rng_slice=np.random.default_rng(SEED+1); sr=[]
    for dim,vals in seg.items():
        vals=np.asarray(vals)
        for g in np.unique(vals):
            a=(vals==g)&(y==1); N=int(a.sum())
            if N==0:continue
            for model in ["CatBoost_RFM","XGBoost_RFM"]:
                other=selections[model]
                plus=int((a&sel&~other).sum());minus=int((a&~sel&other).sum())
                if N>=20:
                    w=rng_slice.multinomial(N,[plus/N,minus/N,(N-plus-minus)/N],size=B)
                    lo,hi=ci((w[:,0]-w[:,1])/N)
                else:lo=hi=np.nan
                sr.append(dict(slice=dim,group=g,comparator=model,actual_positives=N,
                    ours_only_hits=plus,baseline_only_hits=minus,recall_gap=div(plus-minus,N),
                    ci_low=lo,ci_high=hi,ci_note="fixed global policy; exploratory; suppressed for n+<20"))
    write("paired_slice_recall",sr)
    # Exploratory one-vs-rest Fisher exact tests on misses among actual positives.
    # Only n_pos>=20 on both sides; Holm controls this named family, not case selection.
    tests=[]
    for dim,vals in seg.items():
        vals=np.asarray(vals)
        for g in np.unique(vals):
            a=(vals==g)&(y==1); b=(vals!=g)&(y==1)
            if min(a.sum(),b.sum())<20:continue
            tab=[[(a&~sel).sum(),(a&sel).sum()],[(b&~sel).sum(),(b&sel).sum()]]
            odds,pv=fisher_exact(tab)
            tests.append(dict(slice=dim,group=g,n_positive=int(a.sum()),miss=int(tab[0][0]),
                miss_rate=div(tab[0][0],a.sum()),rest_miss_rate=div(tab[1][0],b.sum()),odds_ratio=odds,p=pv))
    if tests:
        for a,q in zip(tests,holm([a["p"] for a in tests])):a["p_holm"]=q
    write("exploratory_miss_associations",tests)
    cal=[];cal_summary=[]
    for model in scores:
        if model=="RFM":continue
        a=scores[model]; bins=np.minimum((a*10).astype(int),9)
        ece=0
        for b in range(10):
            mask=bins==b; N=int(mask.sum())
            if not N:continue
            obs=y[mask].mean(); pred=a[mask].mean(); lo,hi=wilson(y[mask].sum(),N)
            ece+=N/n*abs(obs-pred)
            cal.append(dict(model=model,bin_lower=b/10,bin_upper=(b+1)/10,n=N,mean_score=pred,observed=obs,obs_low=lo,obs_high=hi))
        cal_summary.append(dict(model=model,brier=np.mean((y-a)**2),log_loss=log_loss(y,a,labels=[0,1]),
            ece_fixed_10_bins=ece,mean_score=a.mean(),actual_rate=y.mean(),calibration_bias_pp=100*(y.mean()-a.mean())))
    write("calibration_bins",cal);write("calibration_summary",cal_summary)
    # exact tie/cutoff evidence
    cut=float(np.sort(s)[-k]); around=test.sort_values("rank").iloc[max(0,k-10):k+10]
    write("decision_boundary",around[KEY+["rank","p","y","decision","recency_days","frequency","median_gap_days"]])
    write("cutoff_ties",[dict(model=m,k=k,cutoff=float(np.sort(a)[-k]),n_equal=int((a==np.sort(a)[-k]).sum()),
        n_equal_selected=int(((a==np.sort(a)[-k])&selections[m]).sum())) for m,a in scores.items()])
    print("4/7: case selection, actual outcomes, and local explanations",flush=True)
    # Mandatory top three unconditionally selected. Extra contrasts are deterministic, no cherry-picking.
    def best(mask,by,asc):
        return test.loc[mask].sort_values([by,"customer_id"],ascending=[asc,True]).head(1)
    cases=[]
    for i,r in enumerate(worst.itertuples()):cases.append(("largest_abs_"+str(i+1),r.customer_id))
    for label,mask,by,asc in [
        ("worst_overprediction",y==0,"p",False),
        ("closest_missed_positive",(~sel)&(y==1),"rank",True),
        ("closest_selected_negative",sel&(y==0),"rank",False),
        ("XGB_RFM_rescue_of_ours_miss",(~sel)&selections["XGBoost_RFM"]&(y==1),"p",False),
        ("ours_rescue_of_XGB_RFM_miss",sel&~selections["XGBoost_RFM"]&(y==1),"p",False),
    ]:
        a=best(mask,by,asc)
        if len(a):cases.append((label,a.customer_id.iloc[0]))
    rows=[]
    for role,i in cases:
        r=test.loc[test.customer_id==i].iloc[0].to_dict()
        sh=sorted(FEATURES,key=lambda f:-abs(r["shap_pp_"+f]))
        r.update(case=role,top_shap_1=sh[0],top_shap_2=sh[1],top_shap_3=sh[2],
           prior_last_order_estimate=str((TEST+pd.Timedelta(days=1)-pd.to_timedelta(r["recency_days"],unit="D")).round("min")),
           observed_pattern=("single-order dormant; no recent orders; cadence unavailable" if r["frequency"]==1 and r["recency_days"]>365 else
                             "recent activity/history may support score; outcome disagrees" if r["decision"]=="FP" else "ranking comparison; examine context"),
           causal_status="descriptive evidence only; motivation, exposures and competing retailers unobserved")
        rows.append(r)
    selectcols=["case",*KEY,"y","p","rank","decision","signed_error_pp","absolute_error_pp",
            "target_order_count_30d","target_spend_30d","prior_last_order_estimate",*FEATURES,
            "tenure_days","is_uk","n_distinct_skus","return_invoices","base_probability_pp",*SC,
            "top_shap_1","top_shap_2","top_shap_3","observed_pattern","causal_status",
            *["score_"+m for m in scores],*["rank_"+m for m in scores]]
    cased=pd.DataFrame(rows)[selectcols];write("case_evidence",cased)
    hist=full[full.customer_id.isin(cased.customer_id)&(full.snapshot_date<TEST)]
    write("case_snapshot_history",hist[KEY+FEATURES+["tenure_days"]])
    # Compare signed feature contributions in all four decision outcomes; no causal interpretation.
    shap_summary=[]
    for group,d in test.groupby("decision"):
        for col in SC:
            shap_summary.append(dict(decision=group,feature=col[8:],n=len(d),mean_signed_pp=d[col].mean(),
                    mean_abs_pp=d[col].abs().mean(),median_pp=d[col].median()))
    write("shap_by_decision_outcome",shap_summary)
    # Worst-error concentration on all test cases, no threshold fitted to these results.
    severity=[]
    for n_worst in [3,10,50,100,250,500]:
        d=test.sort_values(["absolute_error_pp","customer_id"],ascending=[False,True]).head(n_worst)
        z=(d.frequency==1)&(d.recency_days>365)
        severity.append(dict(n_worst=n_worst,returners=int(d.y.sum()),single_dormant=int(z.sum()),
                           single_dormant_share=z.mean(),mean_abs_error_pp=d.absolute_error_pp.mean()))
    write("worst_error_concentration",severity)
    # Mutually exclusive taxonomy based on observed covariates, not unobserved causes.
    single=(test.frequency==1).to_numpy(); dormant=(test.recency_days>365).to_numpy()
    inactive=(test.orders_90d==0).to_numpy()
    test["profile"]=np.select([single&dormant,single&inactive,single,~single&inactive],
      ["single >365d","single inactive <=365d","single active90","repeat inactive90"],default="repeat active90")
    taxonomy=test.groupby(["profile","decision"]).agg(n=("y","size"),mean_p=("p","mean"),
        mean_abs_error_pp=("absolute_error_pp","mean"),observed_future_spend=("target_spend_30d","sum")).reset_index()
    write("error_taxonomy",taxonomy)
    write("all_customer_audit",test[KEY+["y","p","rank","decision","signed_error_pp","absolute_error_pp","profile"]+FEATURES+
        ["target_order_count_30d","target_spend_30d"]+["rank_"+m for m in scores]+SC])
    print("5/7: development-month consistency (not independent confirmation)",flush=True)
    times=[]; monthly_slices=[]; devchecks=[]
    for m,path in DEV.items():
        pp=load(path+"/predictions.parquet"); mm=load(path+"/monthly_summary.csv")
        req(set(pp.snapshot_date)==set(pd.date_range("2011-04-30","2011-09-30",freq="ME")),"Unexpected development month")
        for date,g in pp.groupby("snapshot_date"):
            base=full[full.snapshot_date==date].reset_index(drop=True); a=align(g,base,path)
            yy=a.y_true.to_numpy(int); ss=a.y_score.to_numpy(float); ii=order(ss,a.customer_id)
            rr=np.empty(len(a),int);rr[ii]=np.arange(1,len(a)+1); req(np.array_equal(rr,a["rank"]),"Dev rank mismatch")
            st=stats(yy,ss,a.customer_id)
            row=mm[pd.to_datetime(mm.snapshot_date)==date];req(len(row)==1,"Missing development summary")
            for metric in ["lift_at_10","average_precision","roc_auc","precision_at_10","recall_at_10"]:
                close(st[metric],row[metric].iloc[0],"Dev metric mismatch",1e-7)
            times.append(dict(month=date.date(),model=m,source="CV tuning months" if date.month<9 else "development holdout",**st))
            if m==MAIN:
                d=base.assign(y=yy,score_LightGBM=ss,rank_LightGBM=rr)
                for z in groupmetrics(d,{q:v for q,v in segment(d).items() if q in ["single_dormant","recency","frequency"]},[MAIN]):
                    monthly_slices.append(dict(month=date.date(),source="development",**z))
        devchecks.append(dict(input=path,status="PASS",rows=len(pp),detail="all six months match saved metrics"))
    for m in DEV:
        times.append(dict(month=TEST.date(),model=m,source="final test",**stats(y,scores[m],ids)))
    for z in slice_rows:
        if z["model"]==MAIN and z["slice"] in ["single_dormant","recency","frequency"]:monthly_slices.append(dict(month=TEST.date(),source="test",**z))
    write("monthly_performance",times);write("monthly_slices",monthly_slices);write("validation_checks",checks+devchecks)
    print("6/7: figures and operational takeaways",flush=True)
    def save(name):
        plt.tight_layout();plt.savefig(out/(name+".png"),dpi=180,bbox_inches="tight");plt.close()
    fig,ax=plt.subplots(figsize=(7,4))
    bins=np.linspace(0,1,21)
    for value,label,col in [(0,"Did not repurchase","#D97706"),(1,"Repurchased","#2563EB")]:
        ax.hist(s[y==value],bins=bins,weights=np.ones((y==value).sum())/(y==value).sum()*100,
                histtype="step",lw=2,label=label,color=col)
    ax.axvline(cut,color="black",ls="--",label="Top-10% cutoff");ax.set(xlabel="Predicted repurchase probability",ylabel="% of actual class");ax.legend();save("score_distribution")
    fig,ax=plt.subplots(figsize=(7,4))
    for dim in ["recency"]:
        z=pd.DataFrame(slice_rows);z=z[(z.slice==dim)&(z.model==MAIN)]
        orderg=["0-30","30-90","90-180","180-365",">365"];z=z.set_index("group").reindex(orderg)
        ax.errorbar(np.arange(len(z)),z.recall,yerr=[(z.recall-z.recall_low).clip(lower=0),(z.recall_high-z.recall).clip(lower=0)],fmt="o",capsize=4)
        ax.set_xticks(np.arange(len(z)),orderg);ax.set(xlabel="Recency (days; right endpoints inclusive)",ylabel="Recall under global top 10%",ylim=(-.03,1.03))
        for j,p in enumerate(z.positives):ax.text(j,.99,f"n+={int(p)}",ha="center",fontsize=8)
    save("recency_recall")
    fig,ax=plt.subplots(figsize=(5,5));z=pd.DataFrame(cal);z=z[z.model==MAIN]
    ax.plot([0,1],[0,1],ls="--",color="gray");ax.errorbar(z.mean_score,z.observed,yerr=[(z.observed-z.obs_low).clip(lower=0),(z.obs_high-z.observed).clip(lower=0)],fmt="o-",capsize=3)
    ax.set(xlabel="Mean score",ylabel="Observed repurchase rate",xlim=(0,1),ylim=(0,1));save("reliability")
    fig,ax=plt.subplots(figsize=(7,4))
    for m in DEV:
        z=pd.DataFrame(times);z=z[z.model==m];ax.plot(z.month.astype(str),z.lift_at_10,"o-",label=m)
    ax.axhline(2,ls="--",color="gray",label="Decision target");ax.tick_params(axis="x",rotation=35);ax.set(ylabel="Lift@10%");ax.legend(fontsize=8);save("monthly_lift")
    # Optional raw history corroboration. Not needed for the full frozen-prediction audit.
    raw="data/processed/transactions_clean.parquet"
    raw_status="not available locally; case history and outcomes established from snapshot/label artifacts"
    if (root/raw).is_file():
        tx=load(raw); tx["invoice_date"]=pd.to_datetime(tx.invoice_date)
        inv=(tx.groupby(["customer_id","invoice"],as_index=False)
            .agg(invoice_date=("invoice_date","min"),total_amount=("total_amount","sum")))
        cutoff=TEST+pd.Timedelta(days=1)
        past=inv[inv.invoice_date<cutoff]
        future=inv[(inv.invoice_date>=cutoff)&(inv.invoice_date<cutoff+pd.Timedelta(days=30))]
        gp=past.groupby("customer_id")
        rebuilt=pd.DataFrame(dict(frequency=gp.invoice.nunique(),monetary=gp.total_amount.sum(),
            recency_days=(cutoff-gp.invoice_date.max()).dt.total_seconds()/86400))
        days=past[["customer_id"]].assign(day=past.invoice_date.dt.normalize()).drop_duplicates().sort_values(["customer_id","day"])
        gaps=days.groupby("customer_id").day.diff().dt.days
        rebuilt["median_gap_days"]=gaps.groupby(days.customer_id).median()
        rebuilt["recency_over_median_gap"]=rebuilt.recency_days/rebuilt.median_gap_days
        for w in (30,60,90):
            gw=past[past.invoice_date>=cutoff-pd.Timedelta(days=w)].groupby("customer_id")
            rebuilt[f"orders_{w}d"]=gw.invoice.nunique()
            rebuilt[f"spend_{w}d"]=gw.total_amount.sum()
            rebuilt[[f"orders_{w}d",f"spend_{w}d"]]=rebuilt[[f"orders_{w}d",f"spend_{w}d"]].fillna(0)
        gf=future.groupby("customer_id")
        rebuilt["target_order_count_30d"]=gf.invoice.nunique()
        rebuilt["target_spend_30d"]=gf.total_amount.sum()
        rebuilt[["target_order_count_30d","target_spend_30d"]]=rebuilt[["target_order_count_30d","target_spend_30d"]].fillna(0)
        req(set(rebuilt.index)==set(ids),"Raw invoice eligibility mismatch")
        rebuilt=rebuilt.reindex(ids)
        raw_checks=[]
        for col in FEATURES+["target_order_count_30d","target_spend_30d"]:
            close(rebuilt[col],test[col],f"Transaction replay for {col}",atol=.00011)
            raw_checks.append(dict(feature_or_outcome=col,n=n,max_abs_diff=float(np.nanmax(abs(rebuilt[col].to_numpy()-test[col].to_numpy()))),status="PASS"))
        write("raw_full_test_replay",raw_checks)
        cases_tx=inv[inv.customer_id.isin(cased.customer_id)]
        valid=[]
        for cid in cased.customer_id.unique():
            r=test[test.customer_id==cid].iloc[0]; t=cases_tx[cases_tx.customer_id==cid]
            past=t[t.invoice_date<TEST+pd.Timedelta(days=1)]
            future=t[(t.invoice_date>=TEST+pd.Timedelta(days=1))&(t.invoice_date<TEST+pd.Timedelta(days=31))]
            req(past.invoice.nunique()==r.frequency,"Raw history frequency mismatch")
            close((TEST+pd.Timedelta(days=1)-past.invoice_date.max()).total_seconds()/86400,r.recency_days,"Raw latest order timestamp",1e-4)
            req(future.invoice.nunique()==r.target_order_count_30d,"Raw observed label mismatch")
            close(future.total_amount.sum(),r.target_spend_30d,"Raw observed spend",.01)
            valid.append(dict(customer_id=cid,last_purchase=str(past.invoice_date.max()),historical_invoices=past.invoice.nunique(),
                        future_invoices=future.invoice.nunique(),first_future_purchase=str(future.invoice_date.min()),
                        future_spend=future.total_amount.sum()))
        write("raw_case_transaction_verification",valid);raw_status="PASS: all October eligible customers, all 11 frozen features, future invoice counts and spend reproduced; case history verified"
    print("7/7: report and manifest",flush=True)
    m=next(q for q in overview if q["model"]==MAIN)
    dormant_group=(single&dormant); dpos=int((dormant_group&(y==1)).sum()); dmiss=int((dormant_group&(y==1)&~sel).sum())
    h=int(m["hits"]); fn=int(y.sum()-h); fp=k-h
    summary=dict(test_n=n,actual_returners=int(y.sum()),k=k,hits=h,nonreturners_selected=fp,returners_missed=fn,
      top10_lift=m["lift_at_10"],ap=m["average_precision"],top10_precision=m["precision_at_10"],
      top10_recall=m["recall_at_10"],score_cutoff=cut,dormant_single_n=int(dormant_group.sum()),
      dormant_single_actual_returns=dpos,dormant_single_missed=dmiss,
      dormant_single_fraction_all_misses=div(dmiss,fn),dormant_single_recall=div(dpos-dmiss,dpos),
      other_returners_missed=int(fn-dmiss),single_order_actual_returns=int((single&(y==1)).sum()),
      single_order_missed=int((single&(y==1)&~sel).sum()),zero90_actual_returns=int((inactive&(y==1)).sum()),
      zero90_missed=int((inactive&(y==1)&~sel).sum()),raw_evidence=raw_status)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    manifest=dict(base_commit=BASE,retrospective=True,test_date=str(TEST.date()),bootstrap_repetitions=B,seed=SEED,
        resampling="paired October customers, fixed scores, multinomial replicate counts and reranked 10% budget; does not measure month or model-fitting variance",
        subgroup_intervals="Wilson conditional on observed global policy; descriptive",spend_q3_refit=money_cut,
        criteria="domain thresholds defined before this audit, but hypothesis formed after original test cases viewed; exploratory",
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        source_sha256=hashes,raw_case_verification=raw_status)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    (out/"SUCCESS").write_text("All required audit checks completed. Raw transaction check: "+raw_status+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args();req(args.bootstrap>=100,"At least 100 resamples required; use default 2000")
    main(args)
