import json,sys,math,pandas as pd,numpy as np
sys.path.insert(0,'study2')  # run from the repository root
import analyze_study2 as A, study2_config as cfg
from sklearn.metrics import roc_auc_score
pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
# usage: python analyze_study2_revision.py <dir with s2.jsonl and s2_llm_calls.jsonl> <loan data .xlsx>
D=sys.argv[1].rstrip('/')+'/'
X=sys.argv[2]
d=pd.read_excel(X).rename(columns={'ID':'loan_id'})
main=set(d.sample(n=300,random_state=20261217).loan_id); chk=set(d.sample(n=50,random_state=20261218).loan_id)
rows=[json.loads(l) for l in open(D+'s2.jsonl')]
SIG=cfg.SIGNALS; sev={'PUBLISH':0,'REVIEW':1,'ABSTAIN':1,'BLOCK':2}
def frame(rs):
    st=pd.DataFrame(rs).reset_index(drop=True); pol=pd.DataFrame([A.step_policies(r,2) for r in rs]); return pd.concat([st,pol],axis=1)
def W(k,n): lo,hi=A.wilson(k,n); return f'{k}/{n} [{lo:.3f},{hi:.3f}]'
def report(sel,label):
    cl=[r for r in sel if r.get('condition','clean')=='clean']; st=frame(cl)
    print('\n=====',label,'loans',st.loan_id.nunique(),'steps',len(st))
    out=[]
    for t,g in st.groupby('step_type'):
        out.append({'t':t,'n':len(g),**{s:round((g.availability.apply(lambda a:a.get(s))=='computed').mean(),3) for s in ['E','S','L']},'mean':round(g.n_computed.mean(),2)})
    print(pd.DataFrame(out).to_string())
    for p in ['route_naive','route_aware','route_abstain']:
        vc=(st[p].value_counts(normalize=True)*100).round(1).to_dict(); print(p,vc,'single',int(((st[p]=='PUBLISH')&(st.n_computed<2)).sum()))
    for k in [3]:
        print('k3',(pd.Series([A.step_policies(r,k)['route_abstain'] for r in cl]).value_counts(normalize=True)*100).round(1).to_dict())
    sy=st[st.step_type=='synthesize']
    wrong=(sy.agent_correct==False).sum(); print('agent wrong',W(int(wrong),len(sy)))
    corr=sy[sy.agent_correct==True]; fl=corr.route_abstain.isin(['REVIEW','BLOCK'])
    print('correct flagged',W(int(fl.sum()),len(corr)),'blocked',int((corr.route_abstain=='BLOCK').sum()),'final blocked',int(((corr.stage=='final')&(corr.route_abstain=='BLOCK')).sum()),'of',int((corr.stage=='final').sum()))
    print('synth means',sy[SIG].mean().round(3).to_dict())
    print('final decisions',sy[sy.stage=='final'].agent_label.value_counts().to_dict())
    # faults
    pk=lambda r:(r['loan_id'],r['step_index'])
    cm={pk(r):r for r in cl if r['step_type']=='synthesize'}
    fo=[]
    for f in sel:
        if f.get('condition')!='faulted' or f['loan_id']=='L0188': continue
        c=cm.get(pk(f))
        if not c: continue
        f2=dict(f); f2['S']=c['S']; pc,pf2=A.step_policies(c,2),A.step_policies(f2,2)
        dr=lambda s:(c[s]-f[s]) if isinstance(c.get(s),(int,float)) and isinstance(f.get(s),(int,float)) else None
        fo.append(dict(ft=f['fault_type'],L=(dr('L') or 0)>=.15,EV=any((dr(s) or 0)>=.15 for s in 'EV'),EVdef=dr('E') is not None,S=(dr('S') or 0)>=.15,
          Td=pc['T_aware']-pf2['T_aware']>=5,esc=sev[pf2['route_abstain']]>sev[pc['route_abstain']],cpub=pc['route_abstain']=='PUBLISH',dE=dr('E')))
    fo=pd.DataFrame(fo)
    if len(fo):
        print(fo.groupby('ft').agg(n=('L','size'),L=('L','sum'),EV=('EV','sum'),EVdef=('EVdef','sum'),Td=('Td','sum'),esc=('esc','sum'),cpub=('cpub','sum'),S=('S','sum'),dE=('dE','mean')).to_string())
    return st
# MAIN
m=[r for r in rows if r['pass_id']==1 and r['loan_id'] in main and r['regime'] in ('private','private_controlled')]
stp=report([r for r in m if r['regime']=='private'],'MAIN private')
stc=report([r for r in m if r['regime']=='private_controlled'],'MAIN controlled')
# check sample pass1 private vs public
c1=[r for r in rows if r['pass_id']==1 and r['loan_id'] in chk]
report([r for r in c1 if r['regime']=='private'],'CHECK private p1')
stpub=report([r for r in c1 if r['regime']=='public'],'CHECK public p1')
report([r for r in c1 if r['regime']=='private_controlled'],'CHECK controlled p1 (overlap only)')
# outcomes
rng=np.random.default_rng(1)
def bauc(y,s,B=2000):
    y=np.asarray(y);s=np.asarray(s);a=roc_auc_score(y,s);bs=[]
    for _ in range(B):
        i=rng.integers(0,len(y),len(y))
        if y[i].min()!=y[i].max(): bs.append(roc_auc_score(y[i],s[i]))
    return f'{a:.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]'
dd=d[d.loan_id!='L0188'].drop_duplicates('loan_id')
for lab,st in [('private',stp),('controlled',stc)]:
    L=st.groupby('loan_id').agg(mean_T=('T_aware','mean'),zero=('zero_rate','first')).reset_index()
    fin=st[(st.stage=='final')&(st.step_type=='synthesize')][['loan_id','agent_label']]
    L=L.merge(fin,on='loan_id').merge(dd[['loan_id','Observed_Is_Delinquent','Derived_OOF_Delinquency_Risk']],on='loan_id')
    for sub,h in [('all',L),('ex0',L[~L.zero.astype(bool)])]:
        y=h.Observed_Is_Delinquent; ap=h.agent_label=='APPROVE'; N=int(ap.sum())
        print(lab,sub,len(h),int(y.sum()),'AUC T',bauc(y,-h.mean_T),'OOF',bauc(y,h.Derived_OOF_Delinquency_Risk),'appr',N,int(h[ap].Observed_Is_Delinquent.sum()),'OOFsameN',int(h.nsmallest(N,'Derived_OOF_Delinquency_Risk').Observed_Is_Delinquent.sum()),
              {k:(int(g.Observed_Is_Delinquent.sum()),len(g)) for k,g in h.groupby('agent_label')})
# stability
ck=[r for r in rows if r['regime']=='private' and r['loan_id'] in chk and r.get('condition','clean')=='clean']
st=frame(ck); ok=st.groupby('loan_id').pass_id.nunique(); st=st[st.loan_id.isin(ok[ok==5].index)]
v=st.groupby(['loan_id','stage','step_index','step_type']).agg(n=('pass_id','nunique'),sd=('T_aware','std'),fl=('route_abstain','nunique'),lab=('agent_label','nunique')).reset_index(); v=v[v.n==5]
print('\nSTABILITY loans',st.loan_id.nunique(),'steps',len(v),'changed',int((v.fl>1).sum()))
print(v.groupby('step_type').agg(n=('n','size'),ch=('fl',lambda x:int((x>1).sum())),sd=('sd','mean')).round(2).to_string())
print('label changes synth',int((v[v.step_type=='synthesize'].lab>1).sum()))
f=st[(st.stage=='final')&(st.step_type=='synthesize')].groupby('loan_id').agent_label.nunique(); print('final identical',int((f==1).sum()),len(f))
print('reason mean T',round(st[st.step_type=='reason'].T_aware.mean(),2))
# cost
c=pd.DataFrame([json.loads(l) for l in open(D+'s2_llm_calls.jsonl')])
print('\ncalls',len(c),'prompt',c.prompt_tokens.sum(),'completion',c.completion_tokens.sum())
allst=pd.DataFrame(rows); print('total scored steps',len(allst),'loan runs',allst[['regime','pass_id','loan_id']].drop_duplicates().shape[0],'mean latency',round(pd.to_numeric(allst.score_latency_s).mean(),2))
dg=pd.DataFrame([r.get('diagnostics') or {} for r in rows]).fillna(0); print('fallback share',(dg>0).any(axis=1).mean().round(5), (dg>0).mean().round(4).to_dict())
pubd=pd.DataFrame([r.get('diagnostics') or {} for r in rows if r['regime']=='public']).fillna(0); print('public fallback',(pubd>0).mean().round(3).to_dict())
