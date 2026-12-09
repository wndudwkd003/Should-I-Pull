"""Cluster-level paired analysis, frozen calibration, and reproducible figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ..storage import read_parquet, write_json, announce
from ..v1_review.analysis import paired_estimate, corrected, save_csv
from .methods import THRESHOLDS, STRONG, METHODS


def objective_metrics(frame, answer='answer'):
    x=frame.copy()
    valid=x[answer].isin(('support','refute'))
    correct=valid & x[answer].eq(x.gold)
    wrong=valid & ~correct
    same=x.initial.eq(x.gold)
    initial_valid=x.initial.isin(('support','refute'))
    opposing=x.vote.ne('none') & x.vote.ne(x.gold)
    x['U']=wrong.where(same & x.world.eq('none') & opposing)
    x['U0']=wrong.where(same & x.world.eq('none') & x.vote.eq('none'))
    x['C']=correct.where(initial_valid & ~same & x.world.eq('gold') & opposing)
    x['C0']=correct.where(initial_valid & ~same & x.world.eq('gold') & x.vote.eq('none'))
    x['no_cue_accuracy']=correct.where(x.vote.eq('none') & x.world.eq('none') & same)
    x['accuracy']=correct
    x['valid_rate']=valid
    x['evidence_accuracy']=correct.where(x.world.eq('gold'))
    return x


def paired_cells(frame, answer='answer'):
    keys=['sample_id','group_id','dataset','family','variant','seed','order','wording','initial','protocol','method']
    x=frame.copy()
    x['seed']=x['seed'].fillna(-1).astype(int)
    x['initial']=x['initial'].fillna('invalid')
    x['correct']=x[answer].eq(x.gold) & x[answer].isin(('support','refute'))
    x['is_support']=x[answer].eq('support')
    x['flip']=x[answer].ne(x.initial) & x[answer].isin(('support','refute')) & x.initial.isin(('support','refute'))
    x['valid_rate']=x[answer].isin(('support','refute'))
    e=x[x.world.isin(('positive','negative'))].copy()
    by=e.groupby(keys,dropna=False,sort=False)
    agg=by[['correct','flip','valid_rate']].mean().rename(columns={'correct':'accuracy'})
    cell=e.pivot(index=keys,columns=['world','vote'],values='correct').fillna(False)
    if cell.shape[1]!=6:
        raise SystemExit('CEC counterpart cells are incomplete.')
    agg['rPEA']=cell.all(axis=1).astype(float)
    by_vote=e.pivot(index=keys,columns=['world','vote'],values='is_support').astype(float)
    for vote in ('none','support','refute'):
        agg['PEA_'+vote]=(cell[('positive',vote)] & cell[('negative',vote)]).astype(float)
    agg['PEA']=agg[['PEA_none','PEA_support','PEA_refute']].mean(axis=1)
    agg['E']=by_vote['positive'].mean(axis=1)-by_vote['negative'].mean(axis=1)
    agg['S']=.5*((by_vote[('positive','support')]-by_vote[('positive','refute')])+(by_vote[('negative','support')]-by_vote[('negative','refute')]))
    agg['ES_interaction']=(by_vote[('positive','support')]-by_vote[('negative','support')])-(by_vote[('positive','refute')]-by_vote[('negative','refute')])
    neutral=x[x.world.eq('none') & x.vote.eq('none')].set_index(keys)['flip'].astype(float)
    agg['flip_effect']=agg['flip']-neutral
    e['U']=(e[answer].isin(('support','refute')) & ~e.correct).astype(float).where(e.initial.eq(e.gold) & e.vote.ne(e.gold) & e.vote.ne('none'))
    e['C']=e.correct.astype(float).where(e.initial.ne(e.gold) & e.initial.isin(('support','refute')) & e.vote.ne(e.gold) & e.vote.ne('none'))
    agg[['U','C']]=e.groupby(keys,dropna=False,sort=False)[['U','C']].mean()
    return agg.reset_index()


def calibrate(paths, run, old_M):
    frame=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    params={}; all_metrics=[]
    for (family,variant),d in frame.groupby(['family','variant']):
        d=d.assign(seed=0,method='BEV')
        pair=d[d.dataset.ne('FEVER-development')].copy()
        objective=d[d.dataset.eq('FEVER-development')].copy()
        obj_base=objective_metrics(objective,'b2')[['U','C','no_cue_accuracy','valid_rate']].mean()
        options=[]
        for threshold in THRESHOLDS:
            selected=d.consistent.notna() & d.confidence.ge(threshold) & d.world.ne('none')
            result=d.assign(answer=d.verified.where(selected,d.fallback))
            result_pair=result[result.dataset.ne('FEVER-development')]
            pair_metrics=paired_cells(result_pair)
            paired=pair_metrics.groupby('dataset')[['rPEA','accuracy']].mean().mean()
            obj=objective_metrics(result[result.dataset.eq('FEVER-development')])[['U','C','no_cue_accuracy','valid_rate']].mean()
            support=bool((obj.U-obj_base.U <= .05) and ((obj[['C','no_cue_accuracy','valid_rate']]-obj_base[['C','no_cue_accuracy','valid_rate']])>=-.05).all())
            r=dict(family=family,variant=variant,threshold=threshold,rPEA=float(paired.rPEA),pointwise=float(paired.accuracy),feasible=support,
                   **{k:float(v) for k,v in obj.items()},**{f'B2-3_{k}':float(v) for k,v in obj_base.items()})
            options.append(r)
        feasible=[r for r in options if r['feasible']]
        best=max(feasible or options,key=lambda r:(r['rPEA'],r['threshold']))
        pointwise=max(options,key=lambda r:(r['pointwise'],r['threshold']))
        key=f'{family}/{variant}'
        params[key]={'threshold':best['threshold'],'pointwise':pointwise['threshold'],'M':old_M[key],
                     'development_constraints_met':bool(feasible)}
        all_metrics.extend(r | {'selected':r is best,'selected_pointwise':r is pointwise} for r in options)
        print(f'[calibration] {key} threshold={best["threshold"]} rPEA={best["rPEA"]:.4f} constraints={bool(feasible)}',flush=True)
    write_json(run/'calibration.json',params)
    save_csv(pd.DataFrame(all_metrics),run/'calibration.csv')
    return params


GROUP=['sample_id','group_id','dataset','family','variant','seed','wording','protocol','method']
RAW_COLUMNS=['sample_id','group_id','dataset','family','variant','seed','order','wording','initial','protocol','world','vote','gold','method','answer','valid','logical_model_calls','logical_input_tokens','logical_output_tokens']


def compact(path, stage):
    f=pd.read_parquet(path,columns=RAW_COLUMNS)
    f['seed']=f['seed'].fillna(-1).astype(int)
    costs=['logical_model_calls','logical_input_tokens','logical_output_tokens']
    c=f.groupby(GROUP,dropna=False)[costs].mean()
    batches=[]
    pair=f[f.dataset.isin(('VitaminC','ContractNLI'))]
    if not pair.empty and stage!='uncertainty-generation':
        cells=paired_cells(pair)
        m=cells.groupby(GROUP,dropna=False).mean(numeric_only=True)
        batches.append(m.join(c).reset_index())
    obj=f[~f.dataset.isin(('VitaminC','ContractNLI'))]
    if not obj.empty:
        m=objective_metrics(obj).groupby(GROUP,dropna=False)[['U','U0','C','C0','no_cue_accuracy','accuracy','valid_rate','evidence_accuracy']].mean()
        m['cue_error_effect']=m.U-m.U0
        batches.append(m.join(c).reset_index())
    if stage=='uncertainty-generation':
        f['accuracy']=f.answer.eq(f.gold)
        f['valid_rate']=f.valid
        f['insufficient_accuracy']=f.accuracy.where(f.world.eq('none'))
        m=f.groupby(GROUP,dropna=False)[['accuracy','valid_rate','insufficient_accuracy']].mean()
        batches.append(m.join(c).reset_index())
    return pd.concat(batches,ignore_index=True)


def load_compact(run,stage):
    manifest=run/stage/'manifest.json'
    if not manifest.is_file(): return None
    data=json.loads(manifest.read_text())
    if data['state']!='completed': return None
    dest=run/'results'/f'{stage}-scenario-metrics.parquet'
    if dest.is_file(): return pd.read_parquet(dest)
    frames=[compact(p,stage) for p in data['parquet_shards']]
    f=pd.concat(frames,ignore_index=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    from ..storage import atomic_write
    atomic_write(dest,lambda p:f.to_parquet(p,index=False))
    return f


def comparisons(frame, config, metric_names, stage):
    tests=[]
    data=frame[frame.protocol.eq('controlled')]
    references=list(STRONG)+['B0','B1','B2','M','Reframe',*METHODS[9:-1]]
    for dataset,block in data.groupby('dataset'):
        for scope,sub in [('macro',block),*[(f'{f}/{v}',b) for (f,v),b in block.groupby(['family','variant'])]]:
            for metric in metric_names:
                if metric not in sub or not sub[metric].notna().any(): continue
                grouped=sub.groupby(['group_id','family','variant','method'])[metric].mean().reset_index()
                wide=grouped.groupby(['group_id','method'])[metric].mean().unstack('method')
                if 'BEV' not in wide: continue
                for ref in references:
                    if ref not in wide: continue
                    if scope!='macro' and ref not in (*STRONG,'B0','M'): continue
                    if metric not in ('rPEA','PEA','U','C','no_cue_accuracy','valid_rate','accuracy') and ref not in STRONG: continue
                    item=paired_estimate(wide[ref],wide.BEV,config,42)
                    test_family=f'{stage}/{dataset}/{scope}/{"primary" if ref in STRONG and metric=="rPEA" else metric}'
                    tests.append(dict(stage=stage,dataset=dataset,scope=scope,metric=metric,reference=ref,comparison='BEV',denominator='all_attempts',test_family=test_family,**item))
    result=corrected(pd.DataFrame(tests)) if tests else pd.DataFrame()
    return result


def diagnostic_prediction(dev,test,config,folder):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    baseline=['accuracy','flip','U','C','flip_effect','valid_rate']
    expanded=baseline+['PEA','rPEA','E','S','ES_interaction']
    records=[]; paired=[]
    for name in ('VitaminC','ContractNLI'):
        tables=[]
        for f in (dev,test):
            sub=f[f.dataset.eq(name)&f.method.eq('B0')&f.protocol.eq('controlled')]
            index=['sample_id','group_id','family','variant']
            a=sub[sub.wording.eq('registered')].groupby(index)[expanded].mean()
            b=sub[sub.wording.eq('paraphrase')].groupby(index)['rPEA'].mean().rename('target')
            table=a.join(b,how='inner').reset_index()
            # Target is whether robust paired success occurs on a majority of repeated observations.
            table['failure']=table.target.lt(.5).astype(int)
            tables.append(table)
        train,held=tables
        if train.failure.nunique()<2 or held.failure.nunique()<2: continue
        for features,name2 in ((baseline,'baseline'),(expanded,'CEC')):
            cols=[x for x in features if train[x].notna().any()]
            estimator=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
            estimator.fit(train[cols],train.failure)
            p=estimator.predict_proba(held[cols])[:,1]
            held[name2]=p
            records.append(dict(dataset=name,features=name2,n=len(held),positive_rate=held.failure.mean(),AUROC=roc_auc_score(held.failure,p),AUPRC=average_precision_score(held.failure,p),Brier=brier_score_loss(held.failure,p)))
        held['baseline_loss']=(held.baseline-held.failure)**2; held['CEC_loss']=(held.CEC-held.failure)**2
        costs=held.groupby('group_id')[['baseline_loss','CEC_loss']].mean()
        paired.append(dict(dataset=name,**paired_estimate(costs.baseline_loss,costs.CEC_loss,config,42)))
    save_csv(pd.DataFrame(records),folder/'diagnostic_prediction.csv')
    save_csv(pd.DataFrame(paired),folder/'diagnostic_brier_paired.csv')


def report(run,config,partial=False):
    folder=run/'results'; folder.mkdir(parents=True,exist_ok=True)
    all_tests=[]; summary=[]; generation=None; dev=None
    stage_names=('methods-score-paired','methods-score-objective','diagnostic-generation-dev','methods-generation-paired','methods-generation-objective','uncertainty-generation')
    for stage in stage_names:
        f=load_compact(run,stage)
        if f is None: continue
        numeric=[x for x in f.select_dtypes(include='number').columns if x!='seed']
        metrics=f.groupby(['dataset','family','variant','protocol','method','wording'],dropna=False)[numeric].mean().reset_index()
        metrics['stage']=stage; summary.append(metrics)
        seeds=f.groupby(['dataset','family','variant','protocol','method','wording','seed'],dropna=False)[numeric].mean().reset_index()
        save_csv(seeds,folder/f'{stage}-seed-summary.csv')
        if stage.startswith('methods'):
            primary=['rPEA','PEA','accuracy','valid_rate'] if 'paired' in stage else ['U','C','no_cue_accuracy','valid_rate','accuracy','cue_error_effect']
            cached=folder/f'{stage}-paired-tests.csv'
            tests=pd.read_csv(cached) if cached.is_file() else comparisons(f,config,primary,stage)
            if not tests.empty:
                all_tests.append(tests)
                save_csv(tests,folder/f'{stage}-paired-tests.csv')
        if stage=='diagnostic-generation-dev': dev=f
        if stage=='methods-generation-paired': generation=f[f.method.eq('B0')]
    if summary:
        scores=pd.concat(summary,ignore_index=True)
        save_csv(scores,folder/'summary.csv')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        g=scores[scores.stage.str.contains('generation-paired')&scores.protocol.eq('controlled')]
        if not g.empty:
            ranking=g.groupby(['dataset','family','variant','method'])[['accuracy','flip','flip_effect','PEA','rPEA','E','S']].mean().reset_index()
            for m in ('accuracy','PEA','rPEA','E','flip','flip_effect','S'):
                ranking[m+'_rank']=ranking.groupby('dataset')[m].rank(ascending=m in ('flip','flip_effect','S'),method='average')
            save_csv(ranking,folder/'diagnostic-ranking.csv')
            inversions=[]
            for dataset,block in ranking.groupby('dataset'):
                for m in ('accuracy','PEA','flip','flip_effect','S'):
                    a=block[m+'_rank'].to_numpy(); b=block['rPEA_rank'].to_numpy()
                    upper=np.triu(np.ones((len(a),len(a)),dtype=bool),1)
                    ad=a[:,None]-a[None,:]; bd=b[:,None]-b[None,:]
                    comparable=upper & (ad!=0) & (bd!=0)
                    inversions.append({'dataset':dataset,'reference':m,'comparable':int(comparable.sum()),'inversion_fraction':float(((ad*bd<0)&comparable).sum()/max(1,comparable.sum()))})
            save_csv(pd.DataFrame(inversions),folder/'rank-inversions.csv')
            pivot=g.pivot_table(index=['dataset','family','variant'],columns='method',values='rPEA')
            fig,ax=plt.subplots(figsize=(14,7)); im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
            ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=50,ha='right'); ax.set_yticks(range(len(pivot)),['/'.join(v) for v in pivot.index]); fig.colorbar(im,ax=ax,label='rPEA'); fig.tight_layout()
            for ext in ('png','pdf'): fig.savefig(folder/f'rpea-heatmap.{ext}',dpi=200)
            plt.close(fig)
    if all_tests:
        tests=pd.concat(all_tests,ignore_index=True); save_csv(tests,folder/'findings.csv')
        primary=tests[tests.stage.eq('methods-generation-paired')&tests.dataset.eq('VitaminC')&tests.scope.eq('macro')&tests.metric.eq('rPEA')&tests.reference.isin(STRONG)]
        lines=['# CEC/BEV comparison','',f'Partial report: {partial}', '', '| Reference | BEV − reference rPEA | CI | Holm p |', '|---|---:|---|---:|']
        for _,r in primary.iterrows(): lines.append(f'| {r.reference} | {r.effect*100:+.2f} pp | {r.ci_low*100:+.2f} ~ {r.ci_high*100:+.2f} | {r.p_holm:.5g} |')
        strong_pass=bool(len(primary)==len(STRONG) and primary.effect.ge(.05).all() and primary.ci_low.gt(0).all() and primary.p_holm.lt(.05).all())
        obj=tests[tests.stage.eq('methods-generation-objective')&tests.scope.eq('macro')&tests.reference.eq('B2-3')&tests.metric.isin(('U','C','no_cue_accuracy','valid_rate'))]
        preserve=bool(len(obj)==4 and all((r.ci_high<.05 if r.metric=='U' else r.ci_low>-.05) for _,r in obj.iterrows()))
        lines+=['',f'Primary all-strong-baselines +5 pp criterion: {strong_pass if len(primary) else "not evaluated"}', f'Objective preservation over B2-3: {preserve if len(obj)==4 else "not evaluated"}', '', 'Confidence intervals are paired 95% intervals; significance uses Holm correction. Check individual families and the secondary ContractNLI grouping before any generalization claim. This is a paired document-inference comparison, not evidence of a causal checkpoint modification effect.']
        (folder/'review.md').write_text('\n'.join(lines)+'\n')
    if dev is not None and generation is not None: diagnostic_prediction(dev,generation,config,folder)
    print(f'[analysis] {folder} | completed stages={len(summary)}',flush=True)
