"""Reproduces every number in the paper that does not need a GPU, from the saved model outputs.
Usage (from the repository root):  python analysis/reproduce_paper.py
Needs the human data in data/ (see data/README.md). Prints all results and writes analysis/results/.
Bootstrap results can differ in the last digit from the paper if library versions differ."""
import glob, os, numpy as np, pandas as pd, pyreadr, warnings
from pathlib import Path
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]; O = ROOT/'outputs'; RES = ROOT/'analysis'/'results'; RES.mkdir(exist_ok=True)
hits = glob.glob(str(ROOT/'data'/'**'/'t2.rds'), recursive=True)
assert hits, 'Human data not found: unpack kz_multicountry-main.zip into data/ (see data/README.md)'
DATA = hits[0].rsplit(os.sep, 1)[0]
L = lambda f: list(pyreadr.read_r(f'{DATA}/{f}.rds').values())[0]
SC = {'Not at all accurate':1,'Not very accurate':2,'Somewhat accurate':3,'Very accurate':4}
_t2 = L('t2'); _t2 = _t2[_t2.wave=='wave 1'].copy(); _t2['y'] = 5 - _t2.outcome.astype(str).map(SC); _t2 = _t2[_t2.y.notna()]
KEY = ['geo_country_code','caseid','issue']
def attach_human(d):
    """Re-attach the human rating y (higher = more accurate belief) to a public output file."""
    m = d.merge(_t2[KEY+['y']], on=KEY, how='left', validate='one_to_one'); assert m.y.notna().all(); return m
q = attach_human(pd.read_csv(O/'nb2_qwen_outputs.csv')); l = attach_human(pd.read_csv(O/'nb6_llama_outputs.csv'))
assert (q.caseid.values==l.caseid.values).all() and (q.issue.values==l.issue.values).all()
ARM={'fc':'Misinformation & Fact-check','mis':'Misinformation','ctrl':'Control - only outcome'}
B=2000; rng=np.random.default_rng(11)
# ---------- 1. bootstrap CIs, ratios, arm means, digit-bias decomposition ----------
cells=sorted(set(zip(q.geo_country_code,q.issue)))
gid=np.array([cells.index((c,i))*3+['ctrl','mis','fc'].index([k for k,v in ARM.items() if v==t][0])
              for c,i,t in zip(q.geo_country_code,q.issue,q.treatment)])
G=np.eye(18)[gid]
ids=q.caseid.values; uid=np.unique(ids); pos={u:i for i,u in enumerate(uid)}; ix=np.array([pos[i] for i in ids])
Wr=np.array([np.bincount(rng.integers(0,len(uid),len(uid)),minlength=len(uid))[ix] for _ in range(B)],float)  # B x n row weights by respondent
def stats(v):
    v=np.asarray(v,float)
    def f(w):
        num=(w*v)@G; den=w@G; m=(num/den).reshape(6,3)   # cols: ctrl, mis, fc
        return np.r_[(m[:,2]-m[:,1]).mean(),(m[:,1]-m[:,0]).mean(),m.mean(0)]   # corr, misinfo, ctrl, mis, fc
    return f(np.ones(len(v))), np.array([f(w) for w in Wr])
runs={}
runs['Human']=stats(q.y)
for nm,df,cols in [('Qwen',q,['none__A','country__A','real__A','shuffled__A','country__B','real__B','country__C','real__C']),
                   ('Llama',l,['none__A','country__A','real__A','shuffled__A','country__B','real__B','shuffled__B','real__C'])]:
    for c in cols: runs[f'{nm} {c}']=stats(df[c])
H,Hb=runs['Human']
print('== 1. Mean correction effect with respondent-bootstrap 95% CI, and ratio to human (joint bootstrap) ==')
print(f"Human: corr {H[0]:.3f} [{np.percentile(Hb[:,0],2.5):.3f},{np.percentile(Hb[:,0],97.5):.3f}]  misinfo {H[1]:.3f} [{np.percentile(Hb[:,1],2.5):.3f},{np.percentile(Hb[:,1],97.5):.3f}]  arm means ctrl/mis/fc {H[2]:.2f}/{H[3]:.2f}/{H[4]:.2f}")
rows=[]
for k,(s,b) in runs.items():
    if k=='Human': continue
    r=b[:,0]/Hb[:,0]
    rows.append(dict(run=k,corr=s[0],lo=np.percentile(b[:,0],2.5),hi=np.percentile(b[:,0],97.5),ratio=s[0]/H[0],
        ratio_lo=np.percentile(r,2.5),ratio_hi=np.percentile(r,97.5),misinfo=s[1],ctrl=s[2],mis=s[3],fc=s[4]))
T=pd.DataFrame(rows).set_index('run'); print(T.round(3).to_string()); T.round(4).to_csv(RES/'table1_effects_ci.csv')
print('\n== 2. Digit-bias decomposition (raw digit = what the model said before flipping), real persona ==')
for nm in ['Qwen','Llama']:
    df=q if nm=='Qwen' else l
    rawA=5-df['real__A']; rawC=df['real__C']
    sA,bA=stats(rawA); sC,bC=stats(rawC)
    dA,dC=sA[0],sC[0]      # raw fc-mis digit change under A, C (in the raw digit)
    # label-following component (C-A)/2 ; position component (A+C)/2
    lab=(dC-dA)/2; posn=(dA+dC)/2
    labb=(bC[:,0]-bA[:,0])/2; posb=(bA[:,0]+bC[:,0])/2
    print(f"{nm}: raw digit fc-mis under A {dA:+.3f} [{np.percentile(bA[:,0],2.5):+.3f},{np.percentile(bA[:,0],97.5):+.3f}]; under C {dC:+.3f} [{np.percentile(bC[:,0],2.5):+.3f},{np.percentile(bC[:,0],97.5):+.3f}]")
    print(f"   label-following part {lab:+.3f} [{np.percentile(labb,2.5):+.3f},{np.percentile(labb,97.5):+.3f}]  digit/position part {posn:+.3f} [{np.percentile(posb,2.5):+.3f},{np.percentile(posb,97.5):+.3f}]")
    for arm,j in [('ctrl',2),('mis',3),('fc',4)]:
        print(f"   mean raw digit, arm {arm}: A {sA[j]:.2f}  C {sC[j]:.2f}")
print('\n== 3. Supervised ceiling for individual agreement (10 countries, held out, within cell) ==')
L=lambda f: list(pyreadr.read_r(f'{DATA}/{f}.rds').values())[0]
t2,cov=L('t2'),L('t3_2'); t2=t2[t2.wave=='wave 1'].copy()
SC={'Not at all accurate':1,'Not very accurate':2,'Somewhat accurate':3,'Very accurate':4}
t2['y']=5-t2.outcome.astype(str).map(SC); t2=t2[t2.y.notna()]
PC=['birthyr','gender','ideology','partyid','grp_education','grp_income']
P=cov[['caseid','geo_country_code']+PC].drop_duplicates(['caseid','geo_country_code'])
D=t2.merge(P,on=['caseid','geo_country_code'],how='left').reset_index(drop=True)
D['age']=2021-pd.to_numeric(D.birthyr,errors='coerce'); D['ideol']=pd.to_numeric(D.ideology,errors='coerce')
D['age']=D.age.fillna(D.age.median()); D['ideol']=D.ideol.fillna(D.ideol.median())
X=pd.concat([D[['age','ideol']],pd.get_dummies(D[['gender','grp_education','grp_income']].astype(str),drop_first=True).astype(float)],axis=1)
print('features:',list(X.columns))
from sklearn.linear_model import RidgeCV; from sklearn.model_selection import KFold; from sklearn.preprocessing import StandardScaler
def ceiling(shuffle,seed):
    r=np.random.default_rng(seed); P_,T_,C_=[],[],[]
    for key,g in D.groupby(['geo_country_code','issue','treatment']).indices.items():
        idx=np.array(g)
        if len(idx)<25: continue
        Xg=X.values[idx]; yg=D.y.values[idx]; cm=yg.mean()
        if shuffle: Xg=Xg[r.permutation(len(idx))]
        for tr,te in KFold(5,shuffle=True,random_state=seed).split(Xg):
            sc=StandardScaler().fit(Xg[tr]); m=RidgeCV(alphas=np.logspace(-1,3,9)).fit(sc.transform(Xg[tr]),yg[tr]-yg[tr].mean())
            P_.append(m.predict(sc.transform(Xg[te]))); T_.append(yg[te]-cm); C_.append(D.caseid.values[idx][te])
    P_,T_,C_=map(np.concatenate,(P_,T_,C_)); return np.corrcoef(P_,T_)[0,1],len(P_),P_,T_,C_
rr,n,Pp,Tt,Cc=ceiling(False,0)
u,ii=np.unique(Cc,return_inverse=True); br=np.random.default_rng(3); bs=[]
for _ in range(500):
    pick=br.integers(0,len(u),len(u)); cnt=np.bincount(pick,minlength=len(u))[ii].astype(float)
    mp=(cnt*Pp).sum()/cnt.sum(); mt=(cnt*Tt).sum()/cnt.sum()
    bs.append(((cnt*(Pp-mp)*(Tt-mt)).sum())/np.sqrt((cnt*(Pp-mp)**2).sum()*(cnt*(Tt-mt)**2).sum()))
sh=[ceiling(True,s)[0] for s in (1,2,3)]
print(f'real fields: r={rr:.3f} (n={n}) 95% CI [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]; shuffled fields: {np.round(sh,3)}')
print('\n== 4. Split-half ceiling for the 30 human cell effects (10 countries, full sample) ==')
cs=sorted(set(zip(D.geo_country_code,D.issue)))
def effs(frame):
    return np.array([ (frame[(frame.geo_country_code==c)&(frame.issue==i)&(frame.treatment==ARM['fc'])].y.mean()-
                        frame[(frame.geo_country_code==c)&(frame.issue==i)&(frame.treatment==ARM['mis'])].y.mean()) for c,i in cs])
sr=np.random.default_rng(5); rs=[]
for _ in range(200):
    h=sr.random(len(D))<0.5; rs.append(spearmanr(effs(D[h]),effs(D[~h]))[0])
rs=np.array(rs); sb=2*np.mean(rs)/(1+np.mean(rs))
print(f'split-half Spearman mean {rs.mean():.3f} (5-95% {np.percentile(rs,5):.3f}..{np.percentile(rs,95):.3f}); Spearman-Brown full-sample reliability {sb:.3f}; ceiling for observed rho with a perfect model ~ sqrt = {np.sqrt(sb):.2f}')
print('\n== 5. Rank agreement (nb5 cells): permutation p and cell bootstrap CI for rho ==')
c5=pd.read_csv(O/'nb5_ten_countries_cells.csv')
for m in ['real__A','country__A','shuffled__A']:
    a,b_=c5.human_correction.values,c5[f'{m}_correction'].values; rho=spearmanr(a,b_)[0]
    pr=np.random.default_rng(1); perm=[spearmanr(a,pr.permutation(b_))[0] for _ in range(5000)]
    p=np.mean(np.abs(perm)>=abs(rho)); bb=[]
    for _ in range(2000):
        s=pr.integers(0,30,30); 
        if len(set(a[s]))>1 and len(set(b_[s]))>1: bb.append(spearmanr(a[s],b_[s])[0])
    print(f'{m}: rho {rho:+.3f}  perm p {p:.3f}  cell-bootstrap 95% [{np.percentile(bb,2.5):+.3f},{np.percentile(bb,97.5):+.3f}]')
hum_se=c5.human_corr_se.values; print('median human SE of a cell effect',np.median(hum_se).round(3),' SD of human effects across cells',c5.human_correction.std().round(3))
print('\n== 6. Human round-0 fact-check effect, US menstrual claim ==')
g=D[(D.geo_country_code=='United States')&(D.issue=='country specific')]
fc,mi,ct=[g[g.treatment==ARM[k]].y for k in ('fc','mis','ctrl')]
e=fc.mean()-mi.mean(); se=np.sqrt(fc.var()/len(fc)+mi.var()/len(mi)); print(f'ctrl {ct.mean():.3f} mis {mi.mean():.3f} fc {fc.mean():.3f}; effect {e:.3f} [{e-1.96*se:.3f},{e+1.96*se:.3f}]')
print('\n== 7. Social stage, per seed (seeds 0, 1, 2) ==')
S=pd.read_csv(O/'nb4_social_stage_outputs.csv')
conds=['full','independent','shuffled','neutral']
def slope(d):
    d=d.sort_values(['agent','round']); d['prev']=d.groupby('agent').belief.shift(1); d['chg']=d.belief-d.prev; d['gap']=d.peer_prev-d.prev
    d=d[d['round']>=1].dropna(subset=['gap','chg']); return (d.gap*d.chg).sum()/(d.gap**2).sum()
rows=[]
for sd in (0,1,2):
    for c in conds:
        d=S[(S.seed==sd)&(S.cond==c)]; b0=d[d['round']==0].belief; b3=d[d['round']==3].belief
        rows.append(dict(seed=sd,cond=c,change=b3.mean()-b0.mean(),sd0=b0.std(),sd3=b3.std(),slope=slope(d)))
R=pd.DataFrame(rows); print(R.round(3).to_string())
print('\nmean over seeds and SD across seeds (n=3):'); print(R.groupby('cond')[['change','sd3','slope']].agg(['mean','std']).round(3).to_string())
R.round(4).to_csv(RES/'social_stage_per_seed.csv',index=False)

print('\n== 8. Answer entropy (needs outputs/nb7_entropy_*_outputs.csv) ==')
def ent(P):
    P=np.clip(np.asarray(P,float),1e-12,1); P=P/P.sum(-1,keepdims=True); return -(P*np.log2(P)).sum(-1)
cellk=['geo_country_code','issue','treatment']
rows=[]
for tag,name in [('qwen','Qwen'),('llama','Llama')]:
    f=O/f'nb7_entropy_{tag}_outputs.csv'
    if not f.exists(): print('missing', f.name); continue
    E=attach_human(pd.read_csv(f))
    if not rows:
        hum=E.groupby(cellk).y.apply(lambda s: ent(np.bincount(s.astype(int),minlength=5)[1:]/len(s)))
        rows.append(dict(model='Human',run='-',indiv_entropy=np.nan,cell_entropy=hum.mean(),top_prob=np.nan,mass=np.nan,ev_check_r=np.nan))
    ref=q if tag=='qwen' else l
    for col in sorted({c.rsplit('__',1)[0] for c in E.columns if c.endswith('__p1')}):
        P=E[[f'{col}__p{k}' for k in (1,2,3,4)]].values; var=col.split('__')[1]
        Py=P if var=='C' else P[:,::-1]
        mix=pd.DataFrame(Py,index=pd.MultiIndex.from_frame(E[cellk])).groupby(level=[0,1,2]).mean()
        mm=E[KEY+[f'{col}__ev']].merge(ref[KEY+[col]],on=KEY) if col in ref.columns else None
        chk=np.corrcoef(mm[f'{col}__ev'],mm[col])[0,1] if mm is not None else np.nan
        rows.append(dict(model=name,run=col,indiv_entropy=ent(P).mean(),cell_entropy=ent(mix.values).mean(),
                         top_prob=P.max(1).mean(),mass=E[f'{col}__mass'].mean(),ev_check_r=chk))
if rows:
    EN=pd.DataFrame(rows); print(EN.round(3).to_string(index=False)); EN.round(4).to_csv(RES/'answer_entropy.csv',index=False)
