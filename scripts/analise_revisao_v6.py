# -*- coding: utf-8 -*-
"""
ESTUDO_A revisao v6 — analise mestre (le bases ARQUIVADAS; output NO-PHI).
Consolida: complete-case primaria (reproduz submetido) + janelas por coorte + threshold sensitivity
com metrica CONSISTENTE (TWL-only) + IPW + MNAR constrangido pela algebra + figuras.
Primaria INALTERADA; IPW/MNAR sao sensibilidades POST-HOC motivadas por auditoria.
"""
import sys, io, os, json, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8'); warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.families import Binomial
from patsy import dmatrix
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# Source super-bases contain individual-level data and are NOT distributed (LGPD).
# Provide paths at runtime: python analise_revisao_v6.py <ARRUDA_SUPER_BASE.csv> <GALVAO_SUPER_BASE.csv> [OUTDIR]
import os as _os
BA  = sys.argv[1] if len(sys.argv) > 1 else 'PATH_TO_ARRUDA_SUPER_BASE.csv'
BG  = sys.argv[2] if len(sys.argv) > 2 else 'PATH_TO_GALVAO_SUPER_BASE.csv'
OUT = sys.argv[3] if len(sys.argv) > 3 else '.'
RES, TAB, FIG = _os.path.join(OUT,'resultados'), _os.path.join(OUT,'tabelas'), _os.path.join(OUT,'figuras')
for _d in (RES, TAB, FIG): _os.makedirs(_d, exist_ok=True)
ARRUDA_C='#2E86AB'; GALVAO_C='#A23B72'
plt.rcParams.update({'font.family':'sans-serif','font.size':10,'figure.facecolor':'white','axes.grid':True,'grid.alpha':0.2})
R={}

# ===== LOAD complete-case (espelho verificado B1) =====
araw=pd.read_csv(BA,encoding='utf-8-sig',low_memory=False); R['arruda_eligible']=len(araw)
a=araw.dropna(subset=['PESO_PRE','PESO_12M','ALTURA_CM']).copy()
a['ALTURA_M']=a['ALTURA_CM']/100; a['EXCESSO']=a['PESO_PRE']-25*a['ALTURA_M']**2
a=a[(a['EXCESSO']>0)&(a['IMC_PRE']>=30)].copy()
a['EWL']=(a['PESO_PRE']-a['PESO_12M'])/a['EXCESSO']*100
a['TWL']=(a['PESO_PRE']-a['PESO_12M'])/a['PESO_PRE']*100
a['IMC_12M']=a['PESO_12M']/a['ALTURA_M']**2; a['PERDA']=a['PESO_PRE']-a['PESO_12M']; a['COORTE']='Arruda'

graw=pd.read_csv(BG,encoding='utf-8-sig',low_memory=False)
gb=graw[graw['tecnica_ia'].str.upper().str.contains('BYPASS',na=False)].copy(); R['galvao_eligible']=len(gb)
g=gb[gb['data_cirurgia'].notna()&gb['imc_pre'].notna()&(gb['imc_pre']>=30)]
g=g.dropna(subset=['peso_pre','peso_12M','altura']).copy()
g['PESO_IDEAL']=25*g['altura']**2; g['EXCESSO']=g['peso_pre']-g['PESO_IDEAL']; g=g[g['EXCESSO']>0].copy()
g['EWL']=(g['peso_pre']-g['peso_12M'])/g['EXCESSO']*100
g['TWL']=(g['peso_pre']-g['peso_12M'])/g['peso_pre']*100
g['IMC_12M']=g['peso_12M']/g['altura']**2; g['PERDA']=g['peso_pre']-g['peso_12M']; g['COORTE']='Galvao'
g=g.rename(columns={'peso_pre':'PESO_PRE','peso_12M':'PESO_12M','imc_pre':'IMC_PRE','altura':'ALTURA_M','SEXO':'SEXO'})
g['IDADE_CIRURGIA']=pd.to_numeric(g['cf_idade'],errors='coerce'); g.loc[(g.IDADE_CIRURGIA>80)|(g.IDADE_CIRURGIA<15),'IDADE_CIRURGIA']=np.nan
g['ALTURA_CM']=g['ALTURA_M']*100
for df in [a,g]:
    df['DISC_TWL']=((df['TWL']>=20)&(df['EWL']<75)).astype(int)
    df['DISC_EWL']=((df['TWL']<20)&(df['EWL']>=75)).astype(int)
Na,Ng=len(a),len(g); R['Na']=Na; R['Ng']=Ng
R['fu_a']=round(Na/R['arruda_eligible']*100,1); R['fu_g']=round(Ng/R['galvao_eligible']*100,1)

# ===== correlacoes / discordancia / OR / interacao (reproduz) =====
for nm,df,k in [('a',a,'a'),('g',g,'g')]:
    R[f'r_{k}_ewl']=round(float(stats.pearsonr(df['IMC_PRE'],df['EWL'])[0]),3)
    R[f'r_{k}_twl']=round(float(stats.pearsonr(df['IMC_PRE'],df['TWL'])[0]),3)
    R[f'p_{k}_twl']=round(float(stats.pearsonr(df['IMC_PRE'],df['TWL'])[1]),3)
    R[f'beta_{k}_ewl']=round(float(stats.linregress(df['IMC_PRE'],df['EWL']).slope),2)
R['disc_a_n']=int(a.DISC_TWL.sum()); R['disc_a_pct']=round(a.DISC_TWL.mean()*100,1)
R['disc_g_n']=int(g.DISC_TWL.sum()); R['disc_g_pct']=round(g.DISC_TWL.mean()*100,1)
R['ewl_only_a']=int(a.DISC_EWL.sum()); R['ewl_only_g']=int(g.DISC_EWL.sum())
def or5(df):
    X=sm.add_constant(df['IMC_PRE'].values); m=sm.Logit(df['DISC_TWL'].values,X).fit(disp=0)
    o=np.exp(m.params[1]); ci=np.exp(m.conf_int()[1]); return round(o**5,2),round(ci[0]**5,2),round(ci[1]**5,2)
R['OR5_a']=or5(a); R['OR5_g']=or5(g)
comb=pd.concat([a[['IMC_PRE','DISC_TWL','COORTE']],g[['IMC_PRE','DISC_TWL','COORTE']]],ignore_index=True)
comb['G']=(comb.COORTE=='Galvao').astype(int)
Xi=sm.add_constant(np.column_stack([comb.IMC_PRE,comb.G,comb.IMC_PRE*comb.G]))
R['interaction_p']=round(float(sm.Logit(comb.DISC_TWL,Xi).fit(disp=0).pvalues[3]),3)
R['disc45_a']=round(a.loc[a.IMC_PRE>=45,'DISC_TWL'].mean()*100,1); R['disc45_g']=round(g.loc[g.IMC_PRE>=45,'DISC_TWL'].mean()*100,1)
R['meanBMI_a']=round(a.IMC_PRE.mean(),1); R['meanBMI_g']=round(g.IMC_PRE.mean(),1)
R['fem_a']=round((a.SEXO=='Feminino').mean()*100,0); R['fem_g']=round((g.SEXO=='Feminino').mean()*100,0)
R['w_a']=round(a.PESO_PRE.mean(),0); R['w_g']=round(g.PESO_PRE.mean(),0)
R['p45_a']=round((a.IMC_PRE>=45).mean()*100,1); R['p45_g']=round((g.IMC_PRE>=45).mean()*100,1)

# ===== R4: janelas por coorte =====
def win(df,col):
    s=pd.to_numeric(df[col],errors='coerce').dropna(); return [int(s.min()),int(s.median()),int(s.max())]
R['win_arruda_12M']=win(a,'DIAS_12M')
gdpo='dpo_12M' if 'dpo_12M' in g.columns else None
R['win_galvao_12M']=win(g,'dpo_12M') if gdpo else None

# ===== R6: threshold sensitivity METRICA CONSISTENTE (TWL-only) =====
scen=[('20/75',20,75),('20/50',20,50),('25/75',25,75),('30/75',30,75)]
rows=[]
for nm,t,e in scen:
    da=((a.TWL>=t)&(a.EWL<e)).mean()*100; dg=((g.TWL>=t)&(g.EWL<e)).mean()*100
    # total (p/ supplement)
    tota=(((a.TWL>=t)&(a.EWL<e))|((a.TWL<t)&(a.EWL>=e))).mean()*100
    totg=(((g.TWL>=t)&(g.EWL<e))|((g.TWL<t)&(g.EWL>=e))).mean()*100
    rows.append({'scenario':nm,'crossover':round(25*e/(e-t),1),'arruda_TWLonly':round(da,1),'galvao_TWLonly':round(dg,1),
                 'arruda_total':round(tota,1),'galvao_total':round(totg,1)})
pd.DataFrame(rows).to_csv(TAB+r'\Tab_threshold_sensitivity.csv',index=False); R['threshold']=rows

# ===== R2: IPW + MNAR (Galvao) — B8 v2 =====
CROSS=25*75/(75-20)
gp=graw[graw['tecnica_ia'].str.upper().str.contains('BYPASS',na=False)].copy()
gp=gp[gp['data_cirurgia'].notna()]; gp['imc_pre']=pd.to_numeric(gp['imc_pre'],errors='coerce'); gp=gp[gp['imc_pre']>=30]
gp['peso_pre']=pd.to_numeric(gp['peso_pre'],errors='coerce'); gp['altura']=pd.to_numeric(gp['altura'],errors='coerce')
gp=gp[gp['peso_pre'].notna()&gp['altura'].notna()].copy()
gp['age']=pd.to_numeric(gp['cf_idade'],errors='coerce'); gp.loc[(gp.age>80)|(gp.age<15),'age']=np.nan
gp['female']=(gp['SEXO']=='Feminino').astype(float); gp['year']=pd.to_datetime(gp['data_cirurgia'],errors='coerce').dt.year
p12=pd.to_numeric(gp['peso_12M'],errors='coerce')
gp['twl12']=(gp['peso_pre']-p12)/gp['peso_pre']*100; gp['ewl12']=(gp['peso_pre']-p12)/(gp['peso_pre']-25*gp['altura']**2)*100
gp['observed']=p12.notna().astype(int)
for c in ['age','female','year']: gp[c]=gp[c].fillna(gp[c].median())
gp=gp.reset_index(drop=True)
R['ipw_pool']=int(len(gp)); R['ipw_obs']=int(gp.observed.sum()); R['pct_below_cross']=round((gp.imc_pre<=CROSS).mean()*100,1)
def fit_ipw(df):
    sel=smf.glm("observed ~ imc_pre+peso_pre+altura+age+female+year",data=df,family=sm.families.Binomial()).fit()
    df=df.copy(); df['p']=sel.predict(df); pm=df.observed.mean(); o=df[df.observed==1].copy(); o['sw']=pm/o['p']
    lo,hi=o['sw'].quantile([.01,.99]); o['sw']=o['sw'].clip(lo,hi); o['DISC']=((o.twl12>=20)&(o.ewl12<75)).astype(int)
    X=sm.add_constant(o['imc_pre'].values); m=sm.GLM(o.DISC,X,family=sm.families.Binomial(),freq_weights=o.sw).fit()
    return float(np.exp(5*m.params[1])), float(np.average(o.DISC,weights=o.sw)*100)
orp,prev=fit_ipw(gp); R['ipw_OR5']=round(orp,2); R['ipw_prev']=round(prev,1)
boots=[]; rng=np.random.RandomState(20260612)
for _ in range(300):
    try: o,_=fit_ipw(gp.iloc[rng.randint(0,len(gp),len(gp))]); boots.append(o)
    except: pass
R['ipw_OR5_ci']=[round(float(np.percentile(boots,2.5)),2),round(float(np.percentile(boots,97.5)),2)]
obs=gp[gp.observed==1].copy(); obs['DISC']=((obs.twl12>=20)&(obs.ewl12<75)).astype(int)
full=gp.copy(); full['DISC']=np.nan; full.loc[full.observed==1,'DISC']=obs['DISC']; miss=full.observed==0; feas=full.imc_pre>CROSS; med=full.imc_pre.median()
def or5f(col):
    X=sm.add_constant(full['imc_pre'].values); return round(float(np.exp(5*sm.Logit(full[col],X).fit(disp=0).params[1])),2)
full['c1']=full.DISC; full.loc[miss,'c1']=0
full['c2']=full.DISC; full.loc[miss,'c2']=0; full.loc[miss&feas,'c2']=1
full['c3']=full.DISC; full.loc[miss,'c3']=0; full.loc[miss&feas&(full.imc_pre<=med),'c3']=1
R['mnar']={'faltantes_concordantes':or5f('c1'),'disc_onde_factivel':or5f('c2'),'adversarial_constrangido':or5f('c3')}
pd.DataFrame([{'Analysis':'Complete-case (validation cohort)','OR per 5 kg/m²':R['OR5_g'][0],'95% CI':f"{R['OR5_g'][1]}-{R['OR5_g'][2]}"},
              {'Analysis':'IPW (post-hoc, audit-motivated)','OR per 5 kg/m²':R['ipw_OR5'],'95% CI':f"{R['ipw_OR5_ci'][0]}-{R['ipw_OR5_ci'][1]}"},
              {'Analysis':'MNAR — missing assumed concordant','OR per 5 kg/m²':R['mnar']['faltantes_concordantes'],'95% CI':'-'},
              {'Analysis':'MNAR — missing discordant where algebraically feasible','OR per 5 kg/m²':R['mnar']['disc_onde_factivel'],'95% CI':'-'},
              {'Analysis':'MNAR — adversarial (algebra-constrained)','OR per 5 kg/m²':R['mnar']['adversarial_constrangido'],'95% CI':'-'}]
             ).to_csv(TAB+r'\Tab_selection_sensitivity.csv',index=False,encoding='utf-8-sig')

# ===== R8: overlap (de B4, valores ja apurados) =====
R['overlap_source']=17; R['overlap_analytic']=0

# ===== TABELAS 1 e 2 =====
def fmt(s): s=s.dropna(); return f'{s.mean():.1f} ± {s.std():.1f}' if len(s) else '-'
def pct(s,v): s=s.dropna(); n=(s==v).sum(); return f'{n} ({n/len(s)*100:.1f}%)'
t1=[]; t2=[]
for lab,df in [('Arruda (primary)',a),('Galvao (validation)',g)]:
    t1.append({'Cohort':lab,'N':len(df),'Female':f'{int((df.SEXO=="Feminino").sum())} ({(df.SEXO=="Feminino").mean()*100:.1f}%)','Age':fmt(df.IDADE_CIRURGIA),
               'Weight PRE kg':fmt(df.PESO_PRE),'Height cm':fmt(df.ALTURA_CM),'BMI PRE':fmt(df.IMC_PRE),
               'BMI>=45 %':f'{(df.IMC_PRE>=45).mean()*100:.1f}%'})
    t2.append({'Cohort':lab,'%TWL':fmt(df.TWL),'%EWL':fmt(df.EWL),'Weight loss kg':fmt(df.PERDA),'BMI 12M':fmt(df.IMC_12M),
               'TWL-only disc':f'{int(df.DISC_TWL.sum())} ({df.DISC_TWL.mean()*100:.1f}%)','EWL-only':int(df.DISC_EWL.sum())})
pd.DataFrame(t1).to_csv(TAB+r'\Tab1_baseline.csv',index=False); pd.DataFrame(t2).to_csv(TAB+r'\Tab2_outcomes.csv',index=False)

# ===== FIGURAS (fig1 teorica, fig2 zona, fig3 spline) =====
bmir=np.linspace(26,60,500); t75=75*(bmir-25)/bmir; t50=50*(bmir-25)/bmir
fig,ax=plt.subplots(figsize=(8,5))
ax.plot(bmir,t75,color='#E74C3C',lw=2.5,label='%TWL equiv. to 75%EWL'); ax.plot(bmir,t50,color='#F39C12',lw=2.5,ls='--',label='%TWL equiv. to 50%EWL')
ax.axhline(20,color='#2ECC71',lw=2,ls=':',label='20%TWL'); ax.axvline(34.1,color='gray',ls='--',alpha=.5)
ax.annotate('BMI 34.1',xy=(34.1,20),fontsize=8,ha='center',color='gray'); ax.fill_between(bmir[bmir>34.1],20,t75[bmir>34.1],alpha=.15,color='#E74C3C',label='Discordance zone')
ax.set_xlabel('Baseline BMI (kg/m2)'); ax.set_ylabel('% Total Weight Loss'); ax.set_title('Fixed %EWL thresholds vs required %TWL across BMI',fontweight='bold')
ax.legend(fontsize=8,loc='upper left'); ax.set_xlim(26,60); ax.set_ylim(0,50); fig.savefig(FIG+r'\fig1_theoretical_curves.png',dpi=300,bbox_inches='tight'); plt.close()

fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharey=True); bc=np.linspace(26,60,300); teq=75*(bc-25)/bc
for ax,(nm,df,c) in zip(axes,[(f'Primary (N={Na})',a,ARRUDA_C),(f'Validation (N={Ng})',g,GALVAO_C)]):
    conc=~(df.DISC_TWL.astype(bool)|df.DISC_EWL.astype(bool))
    ax.scatter(df.loc[conc,'IMC_PRE'],df.loc[conc,'TWL'],alpha=.25,s=12,color='#BDC3C7',label='Concordant')
    m1=df.DISC_TWL==1; ax.scatter(df.loc[m1,'IMC_PRE'],df.loc[m1,'TWL'],alpha=.6,s=20,color='#E74C3C',label=f'TWL-only (n={int(m1.sum())})')
    m2=df.DISC_EWL==1
    if m2.sum(): ax.scatter(df.loc[m2,'IMC_PRE'],df.loc[m2,'TWL'],alpha=.8,s=40,color='#3498DB',marker='^',label=f'EWL-only (n={int(m2.sum())})')
    ax.plot(bc,teq,color='#E74C3C',lw=2,label='75%EWL equiv.'); ax.axhline(20,color='#2ECC71',lw=2,ls=':',label='20%TWL')
    ax.axvline(34.1,color='gray',lw=1,ls='--',alpha=.6); ax.fill_between(bc,20,teq,where=(bc>34.1),alpha=.08,color='#E74C3C')
    ax.set_xlabel('Baseline BMI (kg/m2)'); ax.set_title(f'{nm}\nTWL-only: {df.DISC_TWL.mean()*100:.1f}%',fontweight='bold',color=c)
    ax.legend(fontsize=7,loc='upper right'); ax.set_xlim(28,58); ax.set_ylim(0,55)
axes[0].set_ylabel('%TWL at 12 months'); fig.suptitle('Individual classification by %TWL and %EWL-equivalent',fontweight='bold',y=1.02)
plt.tight_layout(); fig.savefig(FIG+r'\fig2_discordance_zone.png',dpi=300,bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(8,5))
for nm,df,c,nlab in [('Primary',a,ARRUDA_C,Na),('Validation',g,GALVAO_C,Ng)]:
    d2=df[['IMC_PRE','DISC_TWL']].dropna(); d2=d2[(d2.IMC_PRE>=28)&(d2.IMC_PRE<=55)]
    k=np.percentile(d2.IMC_PRE,[10,50,90]); Xs=dmatrix(f"cr(IMC_PRE,knots={list(k)})",d2,return_type='dataframe')
    mm=GLM(d2.DISC_TWL.values,Xs,family=Binomial()).fit()
    grid=pd.DataFrame({'IMC_PRE':np.linspace(29,54,200)}); Xp=dmatrix(f"cr(IMC_PRE,knots={list(k)})",grid,return_type='dataframe')
    pr=mm.get_prediction(Xp); ax.plot(grid.IMC_PRE,pr.predicted_mean*100,color=c,lw=2.5,label=f'{nm} (N={nlab})')
    ci=pr.conf_int(alpha=.05); ax.fill_between(grid.IMC_PRE,ci[:,0]*100,ci[:,1]*100,color=c,alpha=.15)
ax.axvline(34.1,color='gray',ls='--',alpha=.5); ax.annotate('BMI 34.1',xy=(34.1,5),fontsize=8,color='gray',ha='center')
ax.set_xlabel('Baseline BMI (kg/m2)'); ax.set_ylabel('Predicted P(TWL-only discordance) (%)'); ax.set_title('BMI-dependent probability of discordant classification',fontweight='bold')
ax.legend(fontsize=10); ax.set_xlim(29,54); ax.set_ylim(0,85); fig.savefig(FIG+r'\fig3_spline_probability.png',dpi=300,bbox_inches='tight'); plt.close()

with open(RES+r'\results_v6.json','w',encoding='utf-8') as f: json.dump(R,f,ensure_ascii=False,indent=2)
print(json.dumps(R,ensure_ascii=False,indent=2))
print('\n[OK] revisao v6: tabelas, figuras e results_v6.json gerados.')
