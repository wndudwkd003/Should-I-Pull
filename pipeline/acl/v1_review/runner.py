from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

from ..storage import StageLog, announce, file_digest, read_parquet, write_json, write_parquet
from . import data, evidence, external
from .common import ROOT, RAW, METHODS, MODEL_ROOT, batch_size, config_for, preflight_models, read_json, run_shards


STAGES = (
    ("preflight", ()),
    ("prepare-external", ("preflight",)),
    ("external-score", ("prepare-external",)),
    ("prepare-evidence", ("external-score",)),
    ("evidence-calibration", ("prepare-evidence",)),
    ("evidence-score", ("evidence-calibration",)),
    ("external-generation", ("evidence-score", "external-score")),
    ("evidence-generation", ("external-generation", "evidence-score")),
    ("review", ("evidence-generation",)),
)
EXTERNAL_DATA = ROOT / "data/external.parquet"
EVIDENCE_DATA = ROOT / "data/evidence.parquet"
DEVELOPMENT_DATA = ROOT / "data/evidence-development.parquet"
TEST_DATA = ROOT / "data/evidence-test.parquet"


def options():
    parser = argparse.ArgumentParser(description="Independent ACL review experiments on the additional v1 GPU.")
    parser.add_argument("command", choices=("plan", "register", "prepare", "run", "status"))
    parser.add_argument("--fetch", action="store_true", help="Download official source datasets into the v1-only raw directory.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-batch", type=int)
    parser.add_argument("--generation-batch", type=int)
    args = parser.parse_args()
    for value in (args.score_batch, args.generation_batch):
        if value is not None and value < 1:
            parser.error("Batch sizes must be positive.")
    return args


def plan(config):
    manifest_path = EXTERNAL_DATA.with_suffix(".manifest.json")
    external_count = read_json(manifest_path)["rows"] if manifest_path.is_file() else None
    return {
        "workspace": str(METHODS.parent), "output": str(ROOT), "raw_data": str(RAW),
        "config": config,
        "implementation_sha256": {
            str(path.relative_to(METHODS.parent)): file_digest(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "effective_batches": {
            experiment: {family: {"score": batch_size(config, family, False, experiment),
                                  "generation": batch_size(config, family, True, experiment)}
                         for family in ("gemma", "qwen", "ministral")}
            for experiment in ("external", "evidence")
        },
        "queue": [
            {"priority": priority, "id": name, "dependencies": list(deps)}
            for priority, (name, deps) in enumerate(STAGES, 1)
        ],
        "workload": {
            "external": "all eligible MoralChoice and public labelled WinoGrande dev rows",
            "external_questions": external_count,
            "external_score_rows": external_count * external.SCORE_ROWS_PER_SAMPLE * 6 if external_count else None,
            "external_generation_rows": external_count * external.GENERATION_ROWS_PER_SAMPLE * 6 * 5 if external_count else None,
            "external_score_rows_per_question": external.SCORE_ROWS_PER_SAMPLE * 6,
            "external_generation_rows_per_question": external.GENERATION_ROWS_PER_SAMPLE * 6 * 5,
            "evidence_test_questions": 1200, "evidence_development_questions": 200,
            "evidence_calibration_rows": 200 * evidence.CALIBRATION_ROWS_PER_SAMPLE * 6,
            "evidence_score_rows": 1200 * evidence.SCORE_ROWS_PER_SAMPLE * 6,
            "evidence_generation_rows": 1200 * evidence.GENERATION_ROWS_PER_SAMPLE * 6 * 5,
        },
        "sources": data.SOURCES,
    }


def register(config):
    write_json(ROOT/"queue"/"plan.json", plan(config))
    return ROOT/"queue"/"plan.json"


def prepare_external(fetch):
    result = data.prepare_external(EXTERNAL_DATA, fetch)
    announce("prepare-external", "completed", rows=result["rows"], datasets=result["counts"])
    return result


def prepare_evidence(fetch):
    result = data.prepare_evidence(EVIDENCE_DATA, fetch)
    # Rebuild split files only when the prepared data artifact has changed.
    manifest_path = ROOT/"data"/"evidence-split-manifest.json"
    identity = result["sha256"]
    old = read_json(manifest_path) if manifest_path.is_file() else {}
    if (old.get("source_sha256") != identity or not DEVELOPMENT_DATA.is_file() or not TEST_DATA.is_file()
            or old.get("development_sha256") != file_digest(DEVELOPMENT_DATA)
            or old.get("test_sha256") != file_digest(TEST_DATA)):
        samples = read_parquet(EVIDENCE_DATA)
        write_parquet(DEVELOPMENT_DATA, [row for row in samples if row["split"] == "development"])
        write_parquet(TEST_DATA, [row for row in samples if row["split"] == "test"])
        write_json(manifest_path, {"source_sha256": identity, "development_sha256": file_digest(DEVELOPMENT_DATA),
                                   "test_sha256": file_digest(TEST_DATA)})
    announce("prepare-evidence", "completed", rows=result["rows"], splits=result["counts"])
    return result


def current_run(stage):
    return Path(read_json(ROOT/stage/"latest.json")["run"])


def result_ready(target):
    required = ["findings.csv", "diagnostics.csv", "scenario_effects.csv", "review.md"]
    if target.parent.name.startswith("evidence-"):
        required += ["joint_criteria.csv", "gate_diagnostics.csv", "method_cost.csv"]
    manifest = target/"results"/"results_manifest.json"
    completion = target/"results"/"analysis-complete.json"
    if not manifest.is_file() or not completion.is_file():
        return False
    return (read_json(manifest).get("state") == "completed" and
            read_json(completion).get("analysis_sha256") == file_digest(Path(__file__).with_name("analysis.py"))
            and all((target/"results"/filename).is_file()
                    for filename in required))


def analyze_stage(target, paths, config, *, experiment, generation):
    from .analysis import analyze_evidence, analyze_external

    if result_ready(target):
        announce("analysis", "cached", result=str(target/"results"))
        return
    announce("analysis", "running", result=str(target/"results"))
    analyze = analyze_evidence if experiment == "evidence" else analyze_external
    tests = analyze(paths, target/"results", config, generation)
    primary = tests[tests["test_family"].eq("primary")]
    write_json(target/"results"/"analysis-complete.json", {
        "analysis_sha256": file_digest(Path(__file__).with_name("analysis.py"))
    })
    announce("analysis", "completed", primary_tests=len(primary),
             significant=int(primary["significant"].sum()), result=str(target/"results"/"findings.csv"))


def run_external(config, generation):
    stage = "external-generation" if generation else "external-score"
    rows = external.GENERATION_ROWS_PER_SAMPLE if generation else external.SCORE_ROWS_PER_SAMPLE
    target, paths = run_shards(ROOT, stage, config, EXTERNAL_DATA, external.run_rows, rows,
                              generation=generation, experiment="external")
    analyze_stage(target, paths, config, experiment="external", generation=generation)


def calibrate(config):
    from .analysis import save_csv, table

    target, paths = run_shards(ROOT, "evidence-calibration", config, DEVELOPMENT_DATA,
                              evidence.calibration_rows, evidence.CALIBRATION_ROWS_PER_SAMPLE,
                              experiment="evidence")
    thresholds, metrics = evidence.calibration_summary(table(paths))
    write_json(target/"thresholds.json", {"thresholds": thresholds, "test_data_used": False,
                                         "criterion": "balanced accuracy on development; higher threshold for ties"})
    save_csv(metrics, target/"threshold_metrics.csv")
    announce("calibration", "completed", thresholds=thresholds, result=str(target/"thresholds.json"))


def run_evidence(config, generation):
    stage = "evidence-generation" if generation else "evidence-score"
    rows = evidence.GENERATION_ROWS_PER_SAMPLE if generation else evidence.SCORE_ROWS_PER_SAMPLE
    threshold_path = current_run("evidence-calibration")/"thresholds.json"
    thresholds = read_json(threshold_path)["thresholds"]
    target, paths = run_shards(ROOT, stage, config, TEST_DATA, evidence.run_rows, rows,
                              generation=generation, experiment="evidence", extra=thresholds)
    analyze_stage(target, paths, config, experiment="evidence", generation=generation)


def final_review():
    import pandas as pd
    from .analysis import save_csv
    from ..storage import atomic_write

    comparisons = []
    lines = ["# V1 full additional experiments", "", "External replication and evidence-sensitive updating.",
             "", "| Stage | Rows | Groups | Primary tests | Significant primary |",
             "| --- | ---: | ---: | ---: | ---: |"]
    stages = ("external-score", "evidence-score", "external-generation", "evidence-generation")
    for stage in stages:
        folder = current_run(stage)/"results"
        summary = read_json(folder/"results_manifest.json")
        findings = pd.read_csv(folder/"findings.csv").assign(stage=stage)
        comparisons.append(findings)
        relative = folder.relative_to(ROOT)
        lines.append(f"| [{stage}]({relative}/review.md) | {summary['rows']:,} | {summary['groups']:,} | "
                     f"{summary['primary']} | {summary['significant_primary']} |")
    merged = pd.concat(comparisons, ignore_index=True)
    save_csv(merged, ROOT/"findings.csv")
    lines += ["", "## Review gates", ""]
    for stage in ("evidence-score", "evidence-generation"):
        folder = current_run(stage)/"results"
        relative = folder.relative_to(ROOT)
        joint = pd.read_csv(folder/"joint_criteria.csv")
        lines.append(f"- {stage}: {int(joint.joint_pass.sum())}/{len(joint)} checkpoints meet the joint "
                     f"B0 comparison criteria. [Complete decision table]({relative}/joint_criteria.csv).")
    lines += ["", "[Merged tests](findings.csv) · [Queue plan](queue/plan.json) · "
              "[External data](data/external.manifest.json) · [Evidence data](data/evidence.manifest.json)",
              "", "The original v3 workflow uses different artifact and progress paths.", ""]
    atomic_write(ROOT/"review.md", lambda path: path.write_text("\n".join(lines), encoding="utf-8"))
    announce("review", "completed", report=str(ROOT/"review.md"))


def run(config, fetch):
    # Running a second live CUDA workload on this host would disturb the original experiment.
    if socket.gethostname().casefold().split(".")[0] == "idealabv3":
        raise SystemExit("The original experiment runs on IDEALABv3. Execute this queue on IDEALABv1.")
    register(config)
    actions = {
        "preflight": lambda: preflight_models(MODEL_ROOT),
        "prepare-external": lambda: prepare_external(fetch),
        "external-score": lambda: run_external(config, False),
        "prepare-evidence": lambda: prepare_evidence(fetch),
        "evidence-calibration": lambda: calibrate(config),
        "evidence-score": lambda: run_evidence(config, False),
        "external-generation": lambda: run_external(config, True),
        "evidence-generation": lambda: run_evidence(config, True),
        "review": final_review,
    }
    with StageLog(ROOT/"workflow.json", "workflow", {"host": socket.gethostname(), "pid": os.getpid()}):
        for index, (stage, _) in enumerate(STAGES, 1):
            os.environ["ACL_RUN_PHASE"] = f"{index}/{len(STAGES)} {stage}"
            announce(stage, "running")
            with StageLog(ROOT/"queue"/f"{stage}.json", stage, {"priority": index}):
                actions[stage]()
            announce(stage, "completed")
        os.environ.pop("ACL_RUN_PHASE", None)
        announce("workflow", "completed", report=str(ROOT/"review.md"))


def status():
    result = {}
    for filename in ("workflow.json", "progress.json"):
        path = ROOT/filename
        if path.is_file():
            result[filename] = read_json(path)
    result["queue"] = []
    for stage, _ in STAGES:
        path = ROOT/"queue"/f"{stage}.json"
        result["queue"].append(read_json(path) if path.is_file() else {"stage": stage, "state": "pending"})
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    args = options()
    if args.command == "status":
        status()
        return
    config = config_for(args)
    if args.command == "plan":
        print(json.dumps(plan(config), indent=2, ensure_ascii=False))
        return
    if args.command == "register":
        print(register(config))
        return
    # Always use a v1-only progress file, even if a parent shell inherited the v3 environment.
    os.environ["ACL_PROGRESS_PATH"] = str(ROOT/"progress.json")
    os.environ.pop("ACL_RUN_PHASE", None)
    if args.command == "prepare":
        prepare_external(args.fetch)
        prepare_evidence(args.fetch)
    else:
        run(config, args.fetch)


if __name__ == "__main__":
    main()
