"""Independent, resumable full-experiment workflow; no pilot mode."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from itertools import product

from ..storage import announce, digest, file_digest, read_parquet, save_shard, write_json
from ..trials import sample_batches
from ..v1_review.common import (CHECKPOINTS, MODEL_ROOT, SEEDS, complete, load_model, preflight_models,
                                release_model, read_json, model_specs, METHODS as METOD, ROOT as OLD_ROOT)
from .data import ROOT, DATA, prepare
from .methods import (Engine, METHODS, evaluation_rows, diagnostic_rows, calibration_rows, uncertainty_rows)
from .analysis import calibrate, report


def per_sample(stage, row):
    pair = not row['gold']
    if stage=='development-score': return 72 if pair else 24
    if stage=='uncertainty-generation': return 24
    base=108 if pair else 48
    return base if stage.startswith('diagnostic') else base*len(METHODS)


def make_plan(config):
    stages=[('development-score','development.parquet',False),
            ('methods-score-paired','paired-test.parquet',False),
            ('methods-score-objective','objective-test.parquet',False),
            ('diagnostic-generation-dev','development.parquet',True),
            ('methods-generation-paired','paired-test.parquet',True),
            ('methods-generation-objective','objective-test.parquet',True),
            ('uncertainty-generation','paired-test.parquet',True)]
    plan=[]
    for stage,name,gen in stages:
        rows=read_parquet(DATA/name)
        plan.append(dict(stage=stage,file=name,generation=gen,examples=len(rows),
                         expected_rows=sum(per_sample(stage,r) for r in rows)*len(CHECKPOINTS)*(len(SEEDS) if gen else 1)))
    code={p.name:file_digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    shared=Path(__file__).resolve().parents[1]
    code.update({name:file_digest(shared/name) for name in ('backend.py','trials.py','storage.py','v1_review/common.py','v1_review/analysis.py')})
    return dict(config=config,stages=plan,code=code,data_manifest=file_digest(DATA/'manifest.json'),
                purpose='full frozen paired document inference, no pilot')


def run_stage(stage, config, run, parameters, index, total):
    name, generation=stage['stage'],stage['generation']
    samples=read_parquet(DATA/stage['file'])
    pieces=list(sample_batches(samples,config['shard_size']))
    seeds=SEEDS if generation else (None,)
    fingerprint=digest([run.name,name,parameters])
    target=run/name
    total_shards=len(CHECKPOINTS)*len(pieces)*len(seeds)
    elapsed=perf_counter(); last=elapsed
    done=0; saved_rows=0; new_rows=0; files=[]
    os.environ['ACL_RUN_PHASE']=f'{index}/{total}'
    expected=stage['expected_rows']
    write_json(target/'manifest.json',dict(**stage,state='running',fingerprint=fingerprint))
    for family,variant in CHECKPOINTS:
        checkpoint=target/family/variant
        pending=[]
        for seed, (part,rows) in product(seeds,enumerate(pieces)):
            folder=checkpoint/('score' if seed is None else f'seed-{seed}')/f'part-{part:05d}'
            n=sum(per_sample(name,r) for r in rows)
            files.append(str(folder/'responses.parquet'))
            if complete(folder,fingerprint,n):
                done+=1; saved_rows+=n
            else:
                pending.append((seed,part,rows,folder,n))
        announce(name,'running',checkpoint=f'{family}/{variant}',shards=f'{done}/{total_shards}',rows=f'{saved_rows}/{expected}',percent=round(100*saved_rows/expected,2))
        if not pending:
            continue
        model=load_model(family,variant,config,checkpoint/'model.json')
        size=config['generation_batch'][family] if generation else config['score_batch'][family]
        for seed,part,rows,folder,n in pending:
            started=perf_counter()
            engine=Engine(model,size,(seed or 42)*1_000_003+part*10_007,generation)
            if name=='development-score':
                outcomes=calibration_rows(engine,rows,family,variant)
            elif name.startswith('diagnostic'):
                outcomes=diagnostic_rows(engine,rows,family,variant,seed)
            elif name=='uncertainty-generation':
                outcomes=uncertainty_rows(engine,rows,family,variant,seed,parameters)
            else:
                outcomes=evaluation_rows(engine,rows,family,variant,seed,parameters)
            if len(outcomes)!=n:
                raise SystemExit(f'{name}: expected {n} results, found {len(outcomes)}')
            physical_calls=engine.batch.calls
            save_shard(folder,fingerprint,outcomes,seconds=round(perf_counter()-started,3))
            write_json(folder/'cost.json',{'physical_model_inputs':physical_calls,'logical_rows':n})
            done+=1; saved_rows+=n; new_rows+=n
            del engine,outcomes
            now=perf_counter()
            if now-last>=30 or done==total_shards:
                announce(name,'running',checkpoint=f'{family}/{variant}',shards=f'{done}/{total_shards}',rows=f'{saved_rows}/{expected}',
                         percent=round(100*saved_rows/expected,2),elapsed_seconds=round(now-elapsed),rows_per_second=round(new_rows/max(1,now-elapsed),2))
                last=now
        del model
        release_model()
    write_json(target/'manifest.json',dict(**stage,state='completed',fingerprint=fingerprint,parquet_shards=files))
    announce(name,'completed',rows=saved_rows)
    return [Path(p) for p in files]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','plan','run','status','report'))
    args=parser.parse_args()
    if args.command=='status':
        for p in (ROOT/'queue/plan.json',ROOT/'progress.json'):
            if p.is_file(): print(p.read_text())
        return
    data=prepare()
    if args.command=='prepare':
        print(json.dumps(data,indent=2)); return
    config=dict(device='cuda:0',model_root=str(MODEL_ROOT),models=model_specs(),shard_size=12,
                generation_batch={'gemma':64,'qwen':80,'ministral':80},score_batch={'gemma':96,'qwen':128,'ministral':128},
                bootstrap=10000,permutation=10000,seeds=list(SEEDS),temperature=.7,max_new_tokens=48,
                runtime=read_json(ROOT/'runtime.json') if (ROOT/'runtime.json').is_file() else None)
    plan=make_plan(config)
    run=ROOT/'runs'/digest(plan)[:16]
    plan['run']=str(run)
    if args.command=='report':
        report(run,config); return
    write_json(ROOT/'queue/plan.json',plan)
    print(f'[queue] {len(plan["stages"])} stages | expected logical rows {sum(s["expected_rows"] for s in plan["stages"]):,} | {run.name}',flush=True)
    for s in plan['stages']: print(f'[queue] {s["stage"]}: {s["examples"]} examples, {s["expected_rows"]:,} rows',flush=True)
    if args.command=='plan': return
    os.environ['ACL_PROGRESS_PATH']=str(ROOT/'progress.json')
    preflight_models(MODEL_ROOT)
    thresholds=next((OLD_ROOT/'evidence-calibration').glob('*/thresholds.json'))
    old_M=read_json(thresholds)['thresholds']
    write_json(run/'plan.json',plan)
    parameters={}
    for i,stage in enumerate(plan['stages'],1):
        name=stage['stage']
        paths=run_stage(stage,config,run,parameters,i,len(plan['stages']))
        if name=='development-score':
            parameters=calibrate(paths,run,old_M)
        elif name=='methods-score-objective':
            report(run,config,partial=True)
        elif name=='methods-generation-objective':
            report(run,config,partial=True)
    report(run,config)
    announce('workflow','completed',run=str(run),rows=sum(s['expected_rows'] for s in plan['stages']))

if __name__=='__main__': main()
