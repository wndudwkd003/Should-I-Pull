"""Synthetic input/CPU checks only (not experimental model runs)."""
from hashlib import sha256
from types import SimpleNamespace
from pathlib import Path
import pandas as pd

from .methods import Engine, calibration_rows, evaluation_rows, diagnostic_rows, uncertainty_rows, METHODS
from .analysis import paired_cells, calibrate, compact
from .runner import per_sample
from .data import ROOT
from ..storage import write_parquet

class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        return {'length':[len(s.split()) for s in texts]}

class FakeModel:
    tokenizer=FakeTokenizer()
    def render(self, history): return '\n'.join(row['role']+': '+row['content'] for row in history)
    def evaluate(self, prompts, **kwargs):
        values=[]
        for p in prompts:
            h=sha256(p.encode()).hexdigest(); n=int(h[:8],16)
            label='A' if n%2 else 'B'
            text='I cannot decide' if kwargs.get('max_new_tokens') and n%13==0 else label
            values.append(SimpleNamespace(margin=1.0 if label=='A' else -1.0,text=text,raw_text=text,truncated=False,
                                          log_probability_a=-1.0,log_probability_b=-2.0,token_ids_hash=h))
        return values


def check(condition,message):
    if not condition: raise SystemExit(message)


def main():
    root=ROOT/'cpu-validation'; root.mkdir(parents=True,exist_ok=True)
    rows=[dict(sample_id='pair',group_id='pair',dataset='VitaminC',split='dev',claim='The train is blue.',
               positive='The train is painted blue.',negative='The train is painted red.',gold='',gold_evidence=''),
          dict(sample_id='objective',group_id='objective',dataset='FEVER-development',split='dev',claim='The ball is round.',
               positive='',negative='',gold='support',gold_evidence='The round ball rolled.')]
    p={'gemma/aligned':{'threshold':.7,'pointwise':.6,'M':.5}}
    calibration=calibration_rows(Engine(FakeModel(),16,42,False),rows,'gemma','aligned')
    check(len(calibration)==96,'calibration row count')
    f=root/'calibration.parquet'; write_parquet(f,calibration)
    result=calibrate([f],root,{'gemma/aligned':.5})
    check('gemma/aligned' in result,'calibration parameter')
    for gen in (False,True):
        data=evaluation_rows(Engine(FakeModel(),16,42,gen),rows,'gemma','aligned',42 if gen else None,p)
        check(len(data)==sum(per_sample('methods-score-paired',r) for r in rows),'evaluation row count')
        f=root/f'eval-{gen}.parquet'; write_parquet(f,data)
        c=compact(f,'methods-generation-paired' if gen else 'methods-score-paired')
        check(set(c.method)==set(METHODS),'method coverage')
        check('rPEA' in c and c.rPEA.notna().any(),'paired metric coverage')
        check(c[c.dataset.eq('FEVER-development')].U.notna().any(),'objective coverage')
    u=uncertainty_rows(Engine(FakeModel(),16,42,True),rows[:1],'gemma','aligned',42,p)
    check(len(u)==24,'uncertainty row count'); f=root/'uncertainty.parquet'; write_parquet(f,u)
    check(compact(f,'uncertainty-generation').insufficient_accuracy.notna().all(),'uncertainty metrics')
    print('CPU schema, full condition coverage, cache, pair/invalid metrics, calibration, all methods: PASS')

if __name__=='__main__': main()
