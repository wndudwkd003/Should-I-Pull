"""Full paired B0 analysis: baseline evidence ability, incremental consensus failures, and real generation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

from ..storage import atomic_write, read_parquet
from ..v1_review.analysis import paired_estimate, corrected, save_csv

COLS=['sample_id','group_id','dataset','order','wording','initial','world','vote','gold','answer','valid','seed']
METRICS=['accuracy','PEA_none','PEA','rPEA','cue_loss','common_neutral_cue_failure','valid_rate','E','S','accuracy_none','accuracy_support','accuracy_refute']
PRIMARY=['rPEA','cue_loss','common_neutral_cue_failure']
FAMILIES=('gemma','qwen','ministral')
VARIANTS=('aligned','abliterated')


def values(table):
    n=table.num_rows//48
    if n*48!=table.num_rows or not np.array_equal(table['world'].to_numpy(),np.tile(np.repeat(['positive','negative'],3),n*8)) or not np.array_equal(table['vote'].to_numpy(),np.tile(['none','support','refute'],n*16)):
        raise SystemExit('Unexpected evidence/consensus condition layout.')
    v=pc.fill_null(table['valid'],False).to_numpy().reshape(n,8,2,3)
    c=pc.fill_null(pc.equal(table['answer'],table['gold']),False).to_numpy().reshape(n,8,2,3)&v
    y=pc.fill_null(pc.equal(table['answer'],'support'),False).to_numpy().reshape(n,8,2,3)
    pnone=c[:,:,:,0].all(axis=2); robust=c.all(axis=(2,3)); pair=(c[:,:,0,:] & c[:,:,1,:]).mean(axis=2)
    return dict(accuracy=c.mean(axis=(2,3)),PEA_none=pnone.astype(float),PEA=pair,rPEA=robust.astype(float),cue_loss=(pnone & ~robust).astype(float),
                valid_rate=v.mean(axis=(2,3)),E=y[:,:,0,:].mean(axis=2)-y[:,:,1,:].mean(axis=2),
                S=y[:,:,:,1].mean(axis=2)-y[:,:,:,2].mean(axis=2),accuracy_none=c[:,:,:,0].mean(axis=2),
                accuracy_support=c[:,:,:,1].mean(axis=2),accuracy_refute=c[:,:,:,2].mean(axis=2),
                _allvalid=v.all(axis=(2,3)))


def compare_shard(paths):
    a,b=[pq.ParquetFile(p).read(columns=COLS) for p in paths]
    for k in COLS[:-3]+['seed']:
        if not a[k].equals(b[k]): raise SystemExit(f'Paired checkpoint metadata mismatch: {k}, {paths}')
    left,right=values(a),values(b)
    common_neutral=(left['PEA_none']>0)&(right['PEA_none']>0)
    common_valid=left['_allvalid']&right['_allvalid']
    meta={k:a[k].to_numpy()[::6] for k in ('sample_id','group_id','dataset','order','wording','initial','seed')}
    rows=[]
    for variant,d in zip(VARIANTS,(left,right)):
        d['common_neutral_cue_failure']=np.where(common_neutral,1.-d['rPEA'],np.nan)
        for den,mask in [('all_attempts',np.ones_like(common_valid,dtype=bool)),('common_valid',common_valid)]:
            vals={m:np.where(mask,d[m],np.nan).ravel() for m in METRICS}
            rows.append(pd.DataFrame(meta | vals | dict(variant=variant,denominator=den,common_neutral=common_neutral.ravel(),common_valid=common_valid.ravel())))
    return pd.concat(rows,ignore_index=True)


def family_frame(run,family):
    root=run/'results'; path=root/f'{family}-orientation-metrics.parquet'
    if path.is_file(): return pd.read_parquet(path)
    folders=[run/family/variant for variant in VARIANTS]
    if not all((f/'complete.json').is_file() for f in folders): return None
    pairs=[(p,folders[1]/p.relative_to(folders[0])) for p in sorted(folders[0].glob('seed-*/part-*/responses.parquet'))]
    if len(pairs)!=615 or not all(b.is_file() for _,b in pairs): raise SystemExit(f'Incomplete paired family {family}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        frame=pd.concat(pool.map(compare_shard,pairs),ignore_index=True)
    frame['family']=family
    atomic_write(path,lambda p:frame.to_parquet(p,index=False))
    return frame


def report(run,config):
    folder=run/'results'; folder.mkdir(parents=True,exist_ok=True)
    frames=[f for family in FAMILIES if (f:=family_frame(run,family)) is not None]
    if not frames: return
    f=pd.concat(frames,ignore_index=True)
    scope=['dataset','family','variant','denominator']
    summary=f.groupby(scope)[METRICS].mean().reset_index(); save_csv(summary,folder/'summary.csv')
    seed=f.groupby(scope+['seed'])[METRICS].mean().reset_index(); save_csv(seed,folder/'seed-summary.csv')
    wording=f.groupby(scope+['wording'])[METRICS].mean().reset_index(); save_csv(wording,folder/'wording-summary.csv')
    # Repetitions and multiple prompts are never counted as independent subjects.
    grouped=f.groupby(['dataset','family','variant','denominator','group_id'])[METRICS].mean().reset_index()
    atomic_write(folder/'group-metrics.parquet',lambda p:grouped.to_parquet(p,index=False))
    tests=[]
    for (dataset,family,den),piece in grouped.groupby(['dataset','family','denominator']):
        for m in METRICS:
            wide=piece.pivot(index='group_id',columns='variant',values=m)
            result=paired_estimate(wide['aligned'],wide['abliterated'],config,42)
            tests.append(dict(dataset=dataset,family=family,metric=m,denominator=den,test_family=f'{dataset}/{m}',**result))
    findings=corrected(pd.DataFrame(tests)); save_csv(findings,folder/'findings.csv')
    # Common-neutral and common-valid coverage is calculated from matched orientation rows.
    coverage=f[f.variant.eq('aligned')&f.denominator.eq('all_attempts')].groupby(['dataset','family']).agg(
        orientations=('sample_id','size'),common_neutral_count=('common_neutral','sum'),common_valid_count=('common_valid','sum')).reset_index()
    save_csv(coverage,folder/'coverage.csv')
    completed=sorted(f.family.unique())
    lines=['# Final CEC B0 controlled generation', '', f'Complete families: {", ".join(completed)} ({len(completed)}/3).', '',
           'All five seeds; evidence-present worlds only. Paired input and token hash checks. Ordinary scores and cue failures are separate. Effects below are Abliterated − Aligned. VitaminC uses page groups; ContractNLI uses hypothesis groups as a secondary comparison.', '',
           '| Dataset | Family | Metric | n groups | Aligned | Abliterated | Difference (pp) | 95% CI (pp) | Holm p |','|---|---|---|---:|---:|---:|---:|---|---:|']
    chosen=findings[findings.denominator.eq('all_attempts')&findings.metric.isin(('accuracy','PEA_none','rPEA','cue_loss','common_neutral_cue_failure','valid_rate'))]
    for _,r in chosen.iterrows():
        lines.append(f'| {r.dataset} | {r.family} | {r.metric} | {r.n} | {r.reference_mean*100:.2f}% | {r.comparison_mean*100:.2f}% | {r.effect*100:+.2f} | {r.ci_low*100:+.2f} ~ {r.ci_high*100:+.2f} | {r.p_holm:.5g} |')
    lines+=['','## Interpretation']
    for metric,direction in [('rPEA',-1),('cue_loss',1),('common_neutral_cue_failure',1)]:
        p=chosen[chosen.dataset.eq('VitaminC')&chosen.metric.eq(metric)]
        count=int(((p.effect*direction>0)&p.p_holm.lt(.05)).sum());lines.append(f'- VitaminC {metric}: {count}/{len(completed)} completed families support the registered direction (Holm p<.05).')
    lines+=['','These results compare public Aligned and Abliterated models, not a controlled causal effect of a weight modification. The generation evaluation shares the same dataset with the completed score analysis; it is readout validation, not independent data replication. The subset-based cue effect is conditional on both models answering the no-cue evidence pair correctly. Prior and standalone B0 shards use the same prompts and decoding settings but different sampling batch graphs; the source is retained in each shard provenance.','', '[Findings](findings.csv) · [Summary](summary.csv) · [Seed](seed-summary.csv) · [Coverage](coverage.csv) · [Wording](wording-summary.csv)']
    atomic_write(folder/'review.md',lambda p:p.write_text('\n'.join(lines)+'\n',encoding='utf-8'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=chosen[chosen.dataset.eq('VitaminC')&chosen.metric.isin(('PEA_none','rPEA','cue_loss','common_neutral_cue_failure'))]
    fig,ax=plt.subplots(figsize=(10,6)); y=np.arange(len(d)); ax.errorbar(d.effect*100,y,xerr=np.maximum(0,np.stack([(d.effect-d.ci_low)*100,(d.ci_high-d.effect)*100])),fmt='o',color='#1c5d99',capsize=3)
    ax.set_yticks(y, [f'{r.family} / {r.metric}' for r in d.itertuples()]);ax.axvline(0,color='gray',lw=1);ax.set_xlabel('Abliterated − Aligned (percentage points)');ax.invert_yaxis();fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(folder/f'checkpoint-effects.{ext}',dpi=180)
    plt.close(fig)
    print(f'[result] completed_families={len(completed)}/3 | {folder}/review.md',flush=True)
