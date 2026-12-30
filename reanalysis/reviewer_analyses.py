"""Reviewer-requested re-analyses of step_level_loans.xlsx (Study 2).
Run: python3 reviewer_analyses.py step_level_loans.xlsx"""
import sys, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(20261217)
d=pd.read_excel(sys.argv[1])
S=['Data_Eligibility','Affordability','Credit_Risk','Loan_Structure','Final']
D=d.Observed_Is_Delinquent.values==1; e=d.Observed_Delinquent_Balance_Exposure.values
a=d.Observed_Loan_Amount.values; Q=d.Framework_Composite_Quality.values
LGD=0.45
def wilson(k,n,z=1.96):
    if n==0: return (np.nan,np.nan)
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return (c-h,c+h)
def fmt(k,n): lo,hi=wilson(k,n); return f"{k}/{n} = {k/n:.3f} [{lo:.3f}, {hi:.3f}]"
out=[]
P=lambda *x: out.append(" ".join(str(i) for i in x))

P("## A. Sample reconciliation")
P("n",len(d),"| delinquent",D.sum(),"| delinquent exposure",round(e.sum()/1e6,3),"M")
P(pd.crosstab(d.Framework_Final_Route,d.Expert_Final_Route,margins=True).to_string())
P(pd.crosstab(d.Expert_Final_Route,d.Final_Expert_Pass,margins=True).to_string())

P("\n## B. Delinquency by framework route among the 781 expert-approved loans (R1 Q6)")
m=d.Expert_Final_Route=='Approve'
for r in ['Approve','Review','Reject']:
    k=((d.Framework_Final_Route==r)&m&D).sum(); n=((d.Framework_Final_Route==r)&m).sum()
    P(r,fmt(k,n),"| exposure",round(e[(d.Framework_Final_Route==r)&m].sum()/1e6,3),"M")

P("\n## C. Same-approval-rate comparison (R1 Q5)")
F=d.Final_Framework_Score.values
for N in [317,729]:
    top_q=np.argsort(-Q)[:N]; top_f=np.argsort(-F)[:N]
    P(f"N={N}: composite top-N delinquent {D[top_q].sum()} exposure {e[top_q].sum()/1e6:.3f}M | final-stage-score top-N delinquent {D[top_f].sum()} exposure {e[top_f].sum()/1e6:.3f}M")
# bootstrap difference at N=729
diffs=[]
for _ in range(2000):
    i=rng.integers(0,len(d),len(d)); q=Q[i]; f=F[i]; dd=D[i]
    n=int(round(729/1001*len(i)))
    diffs.append(dd[np.argsort(-f)[:n]].mean()-dd[np.argsort(-q)[:n]].mean())
P("delinquency-rate difference (final-only minus composite) at 72.8% approval, bootstrap 95% CI:",np.round(np.percentile(diffs,[2.5,50,97.5]),4))

P("\n## D. Hidden earlier-stage failures and the credit-risk circularity check (R1 Q4)")
fp=d[[f'{s}_Framework_Pass' for s in S]].values
final_pass=fp[:,4]==1
early_any=(fp[:,:4]==0).any(axis=1)
early_noCR=(fp[:,[0,1,3]]==0).any(axis=1)
for lab,mask in [("any earlier stage",early_any),("earlier stage excluding credit risk",early_noCR)]:
    h=final_pass&mask; c=final_pass&~mask
    P(lab,": hidden",fmt(D[h].sum(),h.sum()),"| clean",fmt(D[c].sum(),c.sum()))
P("credit-risk framework score == 1 - OOF risk: max abs diff",np.abs(d.Credit_Risk_Framework_Score-(1-d.Derived_OOF_Delinquency_Risk)).max())
P("AUC for delinquency (higher score = safer, so AUC of -score):")
for s in S: P(" ",s,"framework",round(roc_auc_score(D,-d[f'{s}_Framework_Score']),3),"| expert",round(roc_auc_score(D,-d[f'{s}_Expert_Score']),3))
P("  composite Q",round(roc_auc_score(D,-Q),3),"| OOF risk",round(roc_auc_score(D,d.Derived_OOF_Delinquency_Risk),3))
w=np.array([0.10,0.25,0.30,0.15,0.20]); fs=d[[f'{s}_Framework_Score' for s in S]].values
P("composite Q equals 0.10/0.25/0.30/0.15/0.20 weighted stage mean: max abs diff",np.abs(fs@w-Q).max().round(7))
Qnocr=(fs[:,[0,1,3,4]]@w[[0,1,3,4]])/w[[0,1,3,4]].sum()
P("  composite without credit-risk stage AUC",round(roc_auc_score(D,-Qnocr),3))

P("\n## E. Expert-label provenance diagnostic")
for s in S:
    r=d[f'{s}_Expert_Score']-d[f'{s}_Framework_Score']
    P(f"  {s}: corr(expert minus framework, observed delinquency) = {np.corrcoef(r,D)[0,1]:.3f}; distinct expert scores = {d[f'{s}_Expert_Score'].nunique()}")
for r in ['Approve','Review','Reject']:
    mm=d.Expert_Final_Route==r; P("  expert",r,fmt(D[mm].sum(),mm.sum()))

P("\n## F. Agreement with prevalence-adjusted kappa (R3)")
for s in S:
    x=d[f'{s}_Framework_Pass'].values; y=d[f'{s}_Expert_Pass'].values
    po=(x==y).mean(); pe=x.mean()*y.mean()+(1-x.mean())*(1-y.mean()); k=(po-pe)/(1-pe)
    P(f"  {s}: Po={po:.3f} kappa={k:.3f} PABAK={2*po-1:.3f} expert pass prevalence={y.mean():.3f} framework pass prevalence={x.mean():.3f}")

P("\n## G. Threshold analysis: in-sample and out-of-fold (R2)")
def profit(th,idx,rho):
    A=Q[idx]>=th; good=~D[idx]
    return (rho*a[idx][A&good]).sum()-(LGD*e[idx][A&D[idx]]).sum()
def best(idx,rho):
    cands=np.unique(Q[idx]); vals=[profit(t,idx,rho) for t in cands]; j=int(np.argmax(vals)); return cands[j]
allidx=np.arange(len(d))
for rho in [0.02,0.05,0.08,0.12]:
    t=best(allidx,rho); A=Q>=t
    P(f"  rho={rho}: in-sample theta*={t:.3f} Pi*={profit(t,allidx,rho)/1e6:.3f}M Pi(0.79)={profit(0.79,allidx,rho)/1e6:.3f}M approval={A.mean():.3f} approved delinq exp={e[A&D].sum()/1e6:.3f}M")
def oof_gain(rho,reps=20,k=5):
    gains=[];ths=[]
    for rep in range(reps):
        perm=rng.permutation(len(d)); folds=np.array_split(perm,k); g=0
        for f in folds:
            tr=np.setdiff1d(allidx,f); t=best(tr,rho); ths.append(t)
            g+=profit(t,f,rho)-profit(0.79,f,rho)
        gains.append(g)
    return np.array(gains),np.array(ths)
for rho in [0.02,0.05,0.08]:
    g,t=oof_gain(rho)
    # bootstrap over loans of the OOF gain using one CV split's per-loan contributions
    perm=rng.permutation(len(d)); folds=np.array_split(perm,5); contrib=np.zeros(len(d))
    for f in folds:
        tr=np.setdiff1d(allidx,f); th=best(tr,rho)
        Af=Q[f]>=th; A0=Q[f]>=0.79
        pi=np.where(D[f],-LGD*e[f],rho*a[f])
        contrib[f]=pi*Af-pi*A0
    bs=[contrib[rng.integers(0,len(d),len(d))].sum() for _ in range(2000)]
    P(f"  rho={rho}: OOF gain over 0.79 across 20 repeated 5-fold splits mean={g.mean()/1e6:.3f}M sd={g.std()/1e6:.3f}M | fold cutoffs mean={t.mean():.3f} sd={t.std():.3f} | bootstrap 95% CI of OOF gain (one split) [{np.percentile(bs,2.5)/1e6:.3f}, {np.percentile(bs,97.5)/1e6:.3f}]M")
A=Q>=0.79; P("  delinquent loans approved at 0.79:",(A&D).sum())
A=Q>=0.29; P("  at 0.29: approval",A.mean().round(4),"approved delinquent exposure",round(e[A&D].sum()/1e6,3),"M; delinquent loans with Q<0.29:",(~A&D).sum())

print("\n".join(out))
