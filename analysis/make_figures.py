"""Rebuilds Figures 1 and 2 of the paper from the saved outputs (styling may differ slightly from the PDF).
Usage (from the repository root):  python analysis/make_figures.py   -> analysis/results/fig1_two_models.pdf, fig2_social.pdf"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; O = ROOT/'outputs'; RES = ROOT/'analysis'/'results'; RES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':7,'axes.spines.top':False,'axes.spines.right':False})
ARM = {'fc':'Misinformation & Fact-check','mis':'Misinformation'}
HUMAN = 0.216   # mean correction effect of the matched human sample (analysis/reproduce_paper.py, section 1)
def corr(d, col):
    m = d.groupby(['geo_country_code','issue','treatment'])[col].mean().unstack()
    return (m[ARM['fc']] - m[ARM['mis']]).mean()
q = pd.read_csv(O/'nb2_qwen_outputs.csv'); l = pd.read_csv(O/'nb6_llama_outputs.csv')
runs = {'Qwen2.5-7B':(q,['none__A','country__A','real__A','shuffled__A','country__B','real__B','country__C','real__C'],'#1f77b4'),
        'Llama-3.1-8B':(l,['none__A','country__A','real__A','shuffled__A','country__B','real__B','shuffled__B','real__C'],'#d95f02')}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
for a, (name, (d, cols, colr)) in zip(ax, runs.items()):
    v = [corr(d, c) for c in cols]
    a.bar(range(len(cols)), v, color=colr); a.axhline(HUMAN, ls=':', color='black', lw=1, label=f'Human {HUMAN}'); a.axhline(0, color='black', lw=0.8)
    a.set_xticks(range(len(cols))); a.set_xticklabels([c.replace('__',' ').replace('shuffled','shuf') for c in cols], rotation=45, ha='right'); a.set_title(name)
ax[0].set_ylabel('Mean correction effect'); ax[0].legend(frameon=False)
plt.tight_layout(); plt.savefig(RES/'fig1_two_models.pdf')
S = pd.read_csv(O/'nb4_social_stage_outputs.csv')
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
for c, colr in zip(['full','independent','shuffled','neutral'], ['#1f77b4','#555555','#d95f02','#1b9e77']):
    g = S[S.cond==c].groupby('round').belief
    ax[0].errorbar(g.mean().index, g.mean(), yerr=1.96*g.std()/np.sqrt(g.count()), marker='o', ms=3, capsize=2, label=c, color=colr)
    ax[1].plot(g.std().index, g.std(), marker='o', ms=3, color=colr)
ax[0].set_ylabel('Mean belief accuracy (1-4)'); ax[1].set_ylabel('SD across agents')
for a in ax: a.set_xlabel('Round'); a.set_xticks([0,1,2,3])
ax[0].legend(frameon=False); plt.tight_layout(); plt.savefig(RES/'fig2_social.pdf')
print('Saved', RES/'fig1_two_models.pdf', RES/'fig2_social.pdf')
