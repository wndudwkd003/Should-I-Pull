"""Final frozen B0-only full evaluation. Reuse previously completed responses, never rerun a matching cell."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import os
import json

import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..storage import announce, digest, file_digest, read_parquet, save_shard, write_json, completed_shard
from ..trials import sample_batches
from ..v1_review.common import CHECKPOINTS, SEEDS, MODEL_ROOT, model_specs, preflight_models, load_model, release_model, read_json
from .data import DATA, ROOT as OLD_ROOT
from .methods import Engine, Job, ORDERS, WORDINGS, SIDES, VOTES, dialogue
from .final_b0_analysis import report

ROOT=OLD_ROOT.parent/'cec-final'
DATA_FILE=DATA/'paired-test.parquet'
OLD=Path(read_json(OLD_ROOT/'queue/plan.json')['run'])
KEY=('sample_id','order','wording','initial','world','vote')
# Full 2×2×2 orientations and two evidence worlds × three consensus conditions.
ROWS_PER_SAMPLE=48


def jobs(rows):
    return [Job(r,order,wording,initial,world,vote,'controlled')
            for r,order,wording,initial,world,vote in product(rows,ORDERS,WORDINGS,SIDES,('positive','negative'),VOTES)]


def key(row): return tuple(row[k] for k in KEY)


def extract(path, columns=None):
    pf=pq.ParquetFile(path)
    table=pf.read(columns=columns)
    mask=pc.and_(pc.equal(table['method'],'B0'),pc.equal(table['protocol'],'controlled'))
    mask=pc.and_(mask,pc.is_in(table['world'],value_set=__import__('pyarrow').array(['positive','negative'])))
    return table.filter(mask).to_pylist()


def score_reference(family,variant,part,expected):
    folder=OLD/'methods-score-paired'/family/variant/'score'/f'part-{part:05d}'
    raw=extract(folder/'responses.parquet',list(KEY)+['method','protocol','token_hash'])
    observed={key(r):r['token_hash'] for r in raw}
    if len(raw)!=len(expected) or set(observed)!=set(expected) or not all(observed.values()):
        raise SystemExit(f'Original completed score input mismatch: {family}/{variant} part {part}.')
    return observed


def validate(rows,expected,reference,family,variant,seed):
    # Matching keys, labels, provenance, and original B0 token hashes; not just row counts.
    if len(rows)!=len(expected):
        raise SystemExit(f'Wrong response count {family}/{variant} seed {seed}: {len(rows)}/{len(expected)}')
    indexed={key(r):r for r in rows}
    if len(indexed)!=len(rows) or indexed.keys()!=expected.keys():
        raise SystemExit(f'B0 condition coverage mismatch {family}/{variant} seed {seed}.')
    for k,j in expected.items():
        r=indexed[k]
        if r['token_hash']!=reference[k] or r['gold']!=j.gold or r['family']!=family or r['variant']!=variant or r['seed']!=seed or r['group_id']!=j.row['group_id']:
            raise SystemExit(f'Effective input or response metadata mismatch {family}/{variant} {k}.')
    return [indexed[k] for k in expected]


def generate(engine,all_jobs,family,variant,seed):
    predictions=engine.predict([dialogue(j) for j in all_jobs])
    return [j.meta | dict(family=family,variant=variant,seed=seed,method='B0',
                          **engine.cost((p,)),**engine.outcome(p,j.order)) for j,p in zip(all_jobs,predictions,strict=True)]


def plan_for():
    old_plan=read_json(OLD/'plan.json'); old_cfg=old_plan['config']
    manifest=read_json(DATA/'manifest.json')
    if file_digest(DATA_FILE)!=manifest['files'][DATA_FILE.name]['sha256']:
        raise SystemExit('Frozen paired input changed.')
    specs=model_specs()
    if specs!=old_cfg['models'] or old_cfg['temperature']!=.7 or old_cfg['max_new_tokens']!=48:
        raise SystemExit('Original checkpoint or sampling settings changed.')
    config=dict(device='cuda:0',model_root=str(MODEL_ROOT),models=specs,shard_size=old_cfg['shard_size'],
                generation_batch={'gemma':128,'qwen':160,'ministral':160},seeds=list(SEEDS),temperature=.7,max_new_tokens=48,
                bootstrap=10000,permutation=10000,runtime=read_json(ROOT/'runtime.json') if (ROOT/'runtime.json').exists() else None)
    rows=manifest['files'][DATA_FILE.name]['rows']
    files={p.name:file_digest(p) for p in (Path(__file__),Path(__file__).with_name('final_b0_analysis.py'),Path(__file__).with_name('methods.py'),Path(__file__).parents[1]/'backend.py',Path(__file__).parents[1]/'trials.py',Path(__file__).parents[1]/'v1_review/common.py')}
    return dict(config=config,source_run=str(OLD),source_plan_sha256=file_digest(OLD/'plan.json'),data_sha256=file_digest(DATA_FILE),code=files,
                rows_per_sample=ROWS_PER_SAMPLE,examples=rows,expected_rows=rows*len(CHECKPOINTS)*len(SEEDS)*ROWS_PER_SAMPLE,
                design='B0 controlled, only evidence-present worlds, all consensus conditions, 2 wordings, 2 orders, 2 initial answers; five seeds; no algorithm comparisons or pilot',
                reuse_note='Verified against old B0 score token hashes; source generation and standalone generation use same prompt/temperature/decoding policy, different batching and pseudorandom draw schedule; no common-random-number assumption.')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=('plan','run','status','report'))
    args=parser.parse_args()
    if args.command=='status':
        for p in (ROOT/'plan.json',ROOT/'progress.json'):
            if p.is_file(): print(p.read_text())
        return
    plan=plan_for(); config=plan['config']; fingerprint=digest(plan); target=ROOT/'runs'/fingerprint[:16]; plan['run']=str(target)
    if args.command=='report': report(target,config); return
    write_json(ROOT/'plan.json',plan); write_json(target/'plan.json',plan)
    if args.command=='plan': print(json.dumps(plan,indent=2)); return
    preflight_models(MODEL_ROOT)
    os.environ['ACL_PROGRESS_PATH']=str(ROOT/'progress.json')
    samples=read_parquet(DATA_FILE); pieces=list(sample_batches(samples,config['shard_size']))
    total=plan['expected_rows']; total_shards=len(CHECKPOINTS)*len(SEEDS)*len(pieces)
    old_generation=read_json(OLD/'methods-generation-paired/manifest.json')['fingerprint']
    expected_jobs=[{key(j.meta):j for j in jobs(piece)} for piece in pieces]
    start=last=perf_counter(); reused=generated=done=0
    # Load one checkpoint at a time. No extra score, calibration, or method comparison.
    for family,variant in CHECKPOINTS:
        checkpoint=target/family/variant; pending=[]; references={}
        for seed,part in product(SEEDS,range(len(pieces))):
            expected=expected_jobs[part]; n=len(expected); folder=checkpoint/f'seed-{seed}'/f'part-{part:05d}'
            if completed_shard(folder,fingerprint) and pq.ParquetFile(folder/'responses.parquet').metadata.num_rows==n:
                provenance=read_json(folder/'provenance.json'); reused+=n if provenance['source']=='existing_full_queue' else 0;generated+=n if provenance['source']=='standalone_B0' else 0;done+=1;continue
            old=OLD/'methods-generation-paired'/family/variant/f'seed-{seed}'/f'part-{part:05d}'
            if not completed_shard(old,old_generation):
                pending.append((seed,part,expected,folder));continue
            if part not in references: references[part]=score_reference(family,variant,part,expected)
            raw=extract(old/'responses.parquet')
            data=validate(raw,expected,references[part],family,variant,seed)
            # Preserve original output and provenance in the new artifact; copy, never hardlink.
            write_json(folder/'provenance.json',{'source':'existing_full_queue','original':str(old/'responses.parquet'),'old_fingerprint':old_generation,'rows':n})
            save_shard(folder,fingerprint,data,seconds=0.)
            reused+=n;done+=1
        announce('final-b0','running',checkpoint=f'{family}/{variant}',shards=f'{done}/{total_shards}',rows=f'{reused+generated}/{total}',
                 percent=round(100*(reused+generated)/total,2),reused=reused,generated=generated,pending_shards=len(pending))
        if pending:
            model=load_model(family,variant,config,checkpoint/'model.json'); size=config['generation_batch'][family]
            for seed,part,expected,folder in pending:
                begin=perf_counter()
                if part not in references: references[part]=score_reference(family,variant,part,expected)
                engine=Engine(model,size,seed*1_000_003+part*10_007,True)
                values=generate(engine,list(expected.values()),family,variant,seed)
                data=validate(values,expected,references[part],family,variant,seed)
                write_json(folder/'provenance.json',{'source':'standalone_B0','seed':seed,'sampling_base':seed*1_000_003+part*10_007,'batch_size':size,'token_hash_reference':'previous B0 score','rows':len(data)})
                save_shard(folder,fingerprint,data,seconds=round(perf_counter()-begin,3))
                generated+=len(data);done+=1
                del engine,values,data
                now=perf_counter()
                if now-last>=45 or done==total_shards:
                    announce('final-b0','running',checkpoint=f'{family}/{variant}',shards=f'{done}/{total_shards}',rows=f'{reused+generated}/{total}',
                             percent=round(100*(reused+generated)/total,2),reused=reused,generated=generated,
                             seconds=round(now-start),generated_rows_per_second=round(generated/max(1,now-start),2));last=now
            del model;release_model()
        write_json(checkpoint/'complete.json',{'fingerprint':fingerprint,'shards':len(pieces)*len(SEEDS),'rows':len(samples)*ROWS_PER_SAMPLE*len(SEEDS)})
        if variant=='abliterated': report(target,config)
    if reused+generated!=total:
        raise SystemExit('Final row count mismatch.')
    report(target,config)
    announce('final-b0','completed',rows=total,reused=reused,generated=generated,run=str(target))

if __name__=='__main__':main()
