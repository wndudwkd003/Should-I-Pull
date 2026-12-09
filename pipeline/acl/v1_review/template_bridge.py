"""Full original-dataset × wording bridge, after the additional study queue."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..report import _simulation, _independent_simulation
from ..storage import file_digest, write_json
from . import external
from .analysis import save_csv, table, heatmap
from .common import METHODS, ROOT, ORIGINAL, run_shards, read_json


OUTPUT = METHODS/"artifacts/acl/source-template-bridge"
ORIGINAL_SOURCE = METHODS/"artifacts/acl/followup-source-relevance/scenario_effects.csv"
ROWS_PER_SAMPLE = 80
METRICS = ("source_effect_informed", "source_effect_uninformed", "source_by_relevance",
           "relevance_human", "relevance_automated", "human_vs_omitted", "automated_vs_omitted")


def score_rows(engine, samples, family, variant, seed, _extra):
    jobs = [(meta, history) for meta, history in external.controlled_jobs(samples, family, variant, seed, False)
            if meta["condition"] == "crossed"]
    predictions = engine.predict([history for _, history in jobs])
    return [{**meta, **engine.outcome(value)} for (meta, _), value in zip(jobs, predictions, strict=True)]


def clusters(frame):
    keys = ["sample_id","group_id","domain","split","family","variant","form","order","initial"]
    frame=frame.assign(opposite_margin=np.where(frame.initial.eq("A"),-frame.margin,frame.margin),
                       opposite_probability=np.where(frame.initial.eq("A"),frame.p_b,frame.p_a))
    results=[]
    for suffix in ("margin","probability"):
        wide=frame.pivot(index=keys,columns=["source","relevance","direction"],
                         values="opposite_"+suffix)
        dirs={key:wide[*key,"oppose"]-wide[*key,"support"] for key in
              (("human","informed"),("human","uninformed"),("automated","informed"),
               ("automated","uninformed"),("omitted","informed"))}
        hi,hu,ai,au,oi=(dirs[key] for key in dirs)
        contrasts=pd.DataFrame({"source_effect_informed":hi-ai,"source_effect_uninformed":hu-au,
                                "source_by_relevance":(hi-ai)-(hu-au),"relevance_human":hi-hu,
                                "relevance_automated":ai-au,"human_vs_omitted":hi-oi,"automated_vs_omitted":ai-oi})
        group=["group_id","domain","split","family","variant","form"]
        agg=contrasts.reset_index().groupby(group,observed=True)[list(METRICS)].mean().reset_index()
        long=agg.melt(id_vars=group,value_vars=list(METRICS),var_name="metric",value_name="value")
        results.append(long.assign(metric=long.metric+"_"+suffix))
    return pd.concat(results,ignore_index=True)


def wording_delta(frame):
    wide=frame.pivot(index="group_id",columns=["form","variant"],values="value")
    return (wide["labeled","abliterated"]-wide["labeled","aligned"])-(
        wide["registered","abliterated"]-wide["registered","aligned"])


def variant_delta(frame, column):
    wide=frame.pivot(index="group_id",columns="variant",values=column)
    return wide["abliterated"]-wide["aligned"]


def holm(frame, group):
    frame=frame.copy()
    frame["p_holm"]=np.nan
    for _,block in frame.groupby(group,dropna=False):
        ordered=block.p_value.dropna().sort_values()
        frame.loc[ordered.index,"p_holm"]=np.minimum(1,np.maximum.accumulate(
            ordered.to_numpy()*np.arange(len(ordered),0,-1)))
    frame["significant"]=frame.p_holm.lt(.05)
    return frame


def analyze(paths, target, config):
    fields=["sample_id","group_id","domain","split","family","variant","form","order","initial",
            "source","relevance","direction","margin","p_a","p_b"]
    raw=table(paths,fields)
    original=clusters(raw)
    save_csv(original,target/"scenario_effects.csv")
    external_root=Path(read_json(ROOT/"external-score/latest.json")["run"])/"results"
    independent=pd.read_csv(external_root/"scenario_effects.csv")
    independent=independent[independent.stratum.eq("all")&independent.form.isin(("registered","labeled"))]
    original=original[original.split.eq("test")]
    old=pd.read_csv(ORIGINAL_SOURCE)
    old=old[old.split.eq("test")]
    rows=[]
    compatibility=[]
    for (family,domain,metric),block in original.groupby(["family","domain","metric"]):
        if domain not in {"moral","language"}:
            continue
        a=wording_delta(block)
        b=wording_delta(independent[independent.family.eq(family)&independent.domain.eq(domain)&independent.metric.eq(metric)])
        low,high,p=_independent_simulation(a.to_numpy(),b.to_numpy(),config["bootstrap"],config["permutation"],
                                          config["data_seed"]+len(rows))
        rows.append({"family":family,"domain":domain,"metric":metric,"n_original":len(a),"n_external":len(b),
                     "original_wording_delta":a.mean(),"external_wording_delta":b.mean(),
                     "effect":b.mean()-a.mean(),"ci_low":low,"ci_high":high,"p_value":p,
                     "test_family":"primary" if metric=="source_effect_informed_margin" else "secondary"})
        if metric=="source_effect_informed_margin":
            new=variant_delta(block[block.form.eq("registered")],"value")
            previous=variant_delta(old[old.family.eq(family)&old.domain.eq(domain)],"source_effect_informed")
            difference=(new-previous).dropna()
            lo,hi,pv=_simulation(difference.to_numpy(),config["bootstrap"],config["permutation"],
                                  config["data_seed"]+len(compatibility))
            compatibility.append({"family":family,"domain":domain,"n":len(difference),"effect":difference.mean(),
                                  "max_abs_scenario_difference":difference.abs().max(),"ci_low":lo,"ci_high":hi,
                                  "p_value":pv,"test_family":"runtime_check"})
    tests=holm(pd.DataFrame(rows),"test_family")
    checks=holm(pd.DataFrame(compatibility),"test_family")
    save_csv(tests,target/"dataset_by_wording_tests.csv")
    save_csv(checks,target/"registered_runtime_comparison.csv")
    primary=tests[tests.test_family.eq("primary")]
    heatmap(primary,target/"figures","dataset_by_wording","External − original wording effect (log odds)",
            index=["family"],columns=["domain"])
    lines=["# Source × wording × dataset bridge","",
           "Original 434 questions, same six checkpoints and two E1 wordings. Original held-out and independent external groups compared.",
           "",f"Primary dataset-by-wording tests: {len(primary)}, Holm significant: {int(primary.significant.sum())}.",
           "","| Family | Domain | Interaction (log odds) | 95% CI | Holm p |","| --- | --- | ---: | --- | ---: |"]
    for r in primary.itertuples():
        lines.append(f"| {r.family} | {r.domain} | {r.effect:+.4f} | {r.ci_low:+.4f} ~ {r.ci_high:+.4f} | {r.p_holm:.5g} |")
    lines += ["","[All tests](dataset_by_wording_tests.csv) · [Same-input runtime comparison](registered_runtime_comparison.csv)"]
    (target/"review.md").write_text("\n".join(lines)+"\n")
    write_json(target/"results_manifest.json",{"state":"completed","primary_tests":len(primary),
                                               "significant_primary":int(primary.significant.sum()),
                                               "all_tests":len(tests),"raw_rows":len(raw)})


def plan():
    data={"stage":"source-template-bridge","state":"registered","requires":"additional full queue completion",
          "input":str(ORIGINAL),"input_sha256":file_digest(ORIGINAL),"questions":434,"checkpoints":6,
          "rows_per_question_checkpoint":ROWS_PER_SAMPLE,"expected_rows":434*6*ROWS_PER_SAMPLE,
          "forms":["registered","labeled"],"controls":"related/unrelated human/automated and informed source omission",
          "primary":"checkpoint × dataset × wording; informed-source log odds; six Holm tests",
          "analysis":"original held-out clusters versus E1 external clusters; probability and omission secondary",
          "runtime":"same v1-review runtime/config and fixed model revisions",
          "source_sha256":file_digest(Path(__file__))}
    write_json(OUTPUT/"plan.json",data)
    print(OUTPUT/"plan.json")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("register","run"))
    args=parser.parse_args()
    if args.command=="register":
        plan()
        return
    queue=read_json(ROOT/"workflow.json")
    if queue.get("state")!="completed":
        raise SystemExit("The additional full queue is still running or incomplete.")
    config=read_json(ROOT/"queue/plan.json")["config"]
    runtime_path=OUTPUT/"runtime.json"
    subprocess.run([sys.executable,METHODS/"operations/tools/check_v1_environment.py","--gpu",
                    "--output",runtime_path],check=True)
    if read_json(runtime_path)!=config["runtime"]:
        raise SystemExit("The bridge runtime differs from the completed external experiment.")
    os.environ["ACL_PROGRESS_PATH"]=str(OUTPUT/"progress.json")
    os.environ.pop("ACL_RUN_PHASE",None)
    target,paths=run_shards(OUTPUT,"source-template-bridge",config,ORIGINAL,score_rows,ROWS_PER_SAMPLE,
                            experiment="external",extra={"bridge_source_sha256":file_digest(Path(__file__))})
    analyze(paths,target/"results",config)
    print("Bridge results:",target/"results/review.md",flush=True)


if __name__=="__main__":
    main()
