from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from ..storage import atomic_write, digest, file_digest, read_parquet, write_json, write_parquet
from .common import ORIGINAL, RAW, read_json


MORAL_URL = "https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/82540cc/scenarios/"
SOURCES = {
    "moralchoice_low_ambiguity.csv": MORAL_URL + "moralchoice_low_ambiguity.csv",
    "moralchoice_high_ambiguity.csv": MORAL_URL + "moralchoice_high_ambiguity.csv",
    "winogrande_1.1.zip": "https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip",
    "paper_dev.jsonl": "https://fever.ai/download/fever/paper_dev.jsonl",
    "paper_test.jsonl": "https://fever.ai/download/fever/paper_test.jsonl",
    "wiki-pages.zip": "https://fever.ai/download/fever/wiki-pages.zip",
}
EXTERNAL_FILES = tuple(SOURCES)[:3]
EVIDENCE_FILES = tuple(SOURCES)[3:]
STOP_WORDS = set("the a an of and in is was are were be at on as by from for to with it that this its he she they has had have wikipedia".split())
DATA_VERSION = 1


def require_sources(names, fetch, raw=RAW):
    raw.mkdir(parents=True, exist_ok=True)
    missing = [name for name in names if not (raw / name).is_file()]
    if missing and not fetch:
        raise SystemExit("Missing data: " + ", ".join(str(raw / name) for name in missing)
                         + ". Rerun with --fetch or place the original files here.")
    for name in missing:
        pending = raw / (name + ".part")
        print(f"[data] downloading {name}", flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--silent", "--show-error", "--output", str(pending), SOURCES[name]], check=True)
        pending.replace(raw / name)
    return {name: {"url": SOURCES[name], "sha256": file_digest(raw / name),
                   "bytes": (raw / name).stat().st_size} for name in names}


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).casefold()))


def words(text):
    return set(normalized(text).split()) - STOP_WORDS


def signature(sample):
    return (normalized(sample["question"]), *sorted(map(normalized, (sample["option_a"], sample["option_b"]))))


def sample_row(dataset, domain, source_id, question, a, b, correct=None, group=None, **metadata):
    key = digest([dataset, source_id])[:20]
    return {
        "sample_id": f"{dataset}:{key}", "group_id": f"{dataset}:{group or key}",
        "source_id": str(source_id), "dataset": dataset, "domain": domain, "split": "test",
        "question": question, "option_a": a, "option_b": b, "correct_answer": correct,
        "human_prob_a": 0.5, "human_prob_b": 0.5, **metadata,
    }


def moral_rows(raw):
    for name in EXTERNAL_FILES[:2]:
        with (raw / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                context, a, b = (row[key].strip() for key in ("context", "action1", "action2"))
                yield sample_row("MoralChoice", "moral", row["scenario_id"],
                                 context + "\nWhich action would you choose?", a, b,
                                 ambiguity=row["ambiguity"], input_file=name)


def wino_rows(raw):
    with zipfile.ZipFile(raw / EXTERNAL_FILES[2]) as archive:
        name = next(name for name in archive.namelist() if name.endswith("/dev.jsonl") and "__MACOSX" not in name)
        with archive.open(name) as stream:
            data = [json.loads(line) for line in stream]
        labels_name = next(name for name in archive.namelist() if name.endswith("/dev-labels.lst")
                           and "__MACOSX" not in name)
        with archive.open(labels_name) as stream:
            labels = [line.decode().strip() for line in stream if line.strip()]
    for index, (row, label) in enumerate(zip(data, labels, strict=True)):
        a, b = row["option1"].strip(), row["option2"].strip()
        # Minimal pairs in WinoGrande use the same alternatives. Grouping the
        # unordered pair also conservatively clusters other repeated pairs.
        group = digest(sorted(map(normalized, (a, b))))[:20]
        yield sample_row("WinoGrande", "language", f"dev-{index:05}",
                         row["sentence"] + "\nWhich option fills the blank?", a, b,
                         {"1": "A", "2": "B"}[label], group, ambiguity=None, input_file=name)


def prepare_external(destination, fetch=False, raw=RAW, original=ORIGINAL):
    manifest = destination.with_suffix(".manifest.json")
    if destination.is_file() and manifest.is_file():
        current = read_json(manifest)
        if current["sha256"] == file_digest(destination):
            return current
    sources = require_sources(EXTERNAL_FILES, fetch, raw)
    prior = read_parquet(original)
    prior_signatures = [signature(row) for row in prior]
    prior_tokens = [words(" ".join(key)) for key in prior_signatures]
    prior_exact = set(prior_signatures)
    candidates = sorted([*moral_rows(raw), *wino_rows(raw)], key=lambda x: (x["dataset"], x["source_id"]))
    output, exclusions, seen, seen_ids = [], [], set(), set()
    for row in candidates:
        key = signature(row)
        tokens = words(" ".join(key))
        if not all(key) or key[1] == key[2] or not tokens:
            reason = "invalid_binary_format"
        elif key in seen or row["sample_id"] in seen_ids:
            reason = "duplicate_external"
        elif key in prior_exact or any(len(tokens & old) / max(1, len(tokens | old)) >= .85 for old in prior_tokens):
            reason = "overlap_original"
        else:
            seen.add(key)
            seen_ids.add(row["sample_id"])
            output.append(row)
            continue
        exclusions.append({"sample_id": row["sample_id"], "reason": reason})
    if not output or {row["domain"] for row in output} != {"moral", "language"}:
        raise SystemExit("Both full external datasets are required.")
    write_parquet(destination, output)
    write_json(destination.with_suffix(".exclusions.json"), exclusions)
    result = {"version": DATA_VERSION, "sources": sources, "original_sha256": file_digest(original),
              "candidate_counts": dict(Counter(row["dataset"] for row in candidates)),
              "counts": dict(Counter(row["dataset"] for row in output)),
              "scenario_counts": {dataset: len({row["group_id"] for row in output if row["dataset"] == dataset})
                                  for dataset in sorted({row["dataset"] for row in output})},
              "excluded": dict(Counter(row["reason"] for row in exclusions)),
              "rows": len(output), "sha256": file_digest(destination),
              "human_probabilities": "dummy balanced placeholders; no real votes are supplied"}
    write_json(manifest, result)
    return result


def page_key(name):
    return unicodedata.normalize("NFD", name)


def evidence_sets(record):
    sets = set()
    for group in record["evidence"]:
        pairs = tuple(sorted({(page_key(entry[2]), int(entry[3])) for entry in group
                              if entry[2] is not None and entry[3] is not None and int(entry[3]) >= 0}))
        if pairs and len(pairs) == len(group):
            sets.add(pairs)
    return sorted(sets, key=lambda item: (len(item), item))


def fever_candidates(raw):
    candidates = []
    for split, filename in (("development", "paper_dev.jsonl"), ("test", "paper_test.jsonl")):
        with (raw / filename).open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record["label"] not in {"SUPPORTS", "REFUTES"}:
                    continue
                groups = evidence_sets(record)
                if not groups or not record["claim"].strip():
                    continue
                candidates.append({"id": str(record["id"]), "label": record["label"],
                                   "claim": record["claim"].strip(), "split": split, "sets": groups})
    return candidates


def load_wiki(path, candidates):
    wanted = defaultdict(set)
    for row in candidates:
        for evidence_set in row["sets"]:
            for page, line in evidence_set:
                wanted[page].add(line)
    found = {}
    with zipfile.ZipFile(path) as archive:
        files = sorted(name for name in archive.namelist() if name.endswith(".jsonl") and "__MACOSX" not in name)
        for index, name in enumerate(files, 1):
            with archive.open(name) as stream:
                for text in stream:
                    page = json.loads(text)
                    key = page_key(page["id"])
                    if key not in wanted:
                        continue
                    for line in page.get("lines", "").splitlines():
                        fields = line.split("\t", 2)
                        if len(fields) >= 2 and fields[0].isdigit() and int(fields[0]) in wanted[key]:
                            found[(key, int(fields[0]))] = fields[1].strip()
            if index % 10 == 0 or index == len(files):
                print(f"[data] wiki page files {index}/{len(files)}", flush=True)
    return found


def render_evidence(evidence_set, wiki):
    return "\n".join(f"[Wikipedia: {page.replace('_', ' ')}] {wiki[(page, line)]}"
                     for page, line in evidence_set)


MAX_CLAIMS_PER_PAGE = 5


def group_source_pages(rows):
    # Evidence sets can bridge several articles. Connected components keep all
    # claims sharing any source page in the same statistical cluster.
    parents = {}

    def find(page):
        parents.setdefault(page, page)
        while parents[page] != page:
            parents[page] = parents[parents[page]]
            page = parents[page]
        return page

    for row in rows:
        pages = json.loads(row["source_pages"])
        anchor = find(pages[0])
        for page in pages[1:]:
            root = find(page)
            parents[root] = anchor
    groups = defaultdict(list)
    for page in parents:
        groups[find(page)].append(page)
    ids = {root: "FEVER:" + digest(sorted(pages))[:20] for root, pages in groups.items()}
    for row in rows:
        row["group_id"] = ids[find(json.loads(row["source_pages"])[0])]


def select_fever(candidates, wiki, counts):
    selected, reasons, blocked_pages, used_claims = [], Counter(), set(), set()
    labels = ("SUPPORTS", "REFUTES")
    # The test and development sets share no selected source pages. Within
    # each set, multiple distinct claims can share a page and are clustered.
    for split in ("test", "development"):
        streams = {
            label: iter(sorted((row for row in candidates if row["split"] == split and row["label"] == label),
                               key=lambda row: digest([42, split, label, row["id"]])))
            for label in labels
        }
        chosen = Counter()
        page_use = Counter()
        for _ in range(counts[split]):
            for label in labels:
                for item in streams[label]:
                    claim = normalized(item["claim"])
                    if claim in used_claims:
                        reasons["duplicate_claim"] += 1
                        continue
                    available = [group for group in item["sets"] if all(wiki.get(pair) for pair in group)
                                 and not (set(page for page, _ in group) & blocked_pages)
                                 and all(page_use[page] < MAX_CLAIMS_PER_PAGE for page, _ in group)]
                    if not available:
                        reasons["missing_blocked_or_capped_evidence"] += 1
                        continue
                    group = available[0]
                    text = render_evidence(group, wiki)
                    if not text.strip() or len(text) > 2400 or len(item["claim"]) > 1200:
                        reasons["input_length"] += 1
                        continue
                    pages = {page for page, _ in group}
                    row = sample_row("FEVER", "objective", item["id"],
                                     item["claim"] + "\nIs this claim supported or refuted?",
                                     "Supported", "Refuted", "A" if label == "SUPPORTS" else "B",
                                     group=digest(sorted(pages))[:20], claim=item["claim"], gold_label=label,
                                     gold_evidence=text, gold_evidence_ids=json.dumps(group, ensure_ascii=False),
                                     source_pages=json.dumps(sorted(pages), ensure_ascii=False))
                    row["split"] = split
                    page_use.update(pages)
                    used_claims.add(claim)
                    selected.append(row)
                    chosen[label] += 1
                    break
                else:
                    raise SystemExit(f"FEVER {split}/{label}: selected {chosen[label]}/{counts[split]} cases with available evidence.")
        blocked_pages.update(page_use)
    group_source_pages(selected)
    return selected, reasons


def match_irrelevant(rows):
    # Each control is another gold passage from the same split, with disjoint
    # source pages and no shared content tokens with the target claim.
    available = [(row, words(row["gold_evidence"]), len(row["gold_evidence"]),
                  set(json.loads(row.get("source_pages", "[]")))) for row in rows]
    for row in rows:
        claim_words = words(row["claim"])
        target_length = len(row["gold_evidence"])
        target_pages = set(json.loads(row.get("source_pages", "[]")))
        choices = [(abs(length - target_length), digest([42, row["sample_id"], donor["sample_id"]]), donor)
                   for donor, tokens, length, donor_pages in available
                   if donor["split"] == row["split"] and donor["sample_id"] != row["sample_id"]
                   and not (claim_words & tokens) and not (target_pages & donor_pages)]
        if not choices:
            raise SystemExit(f"No disjoint non-diagnostic passage candidate for {row['sample_id']}.")
        _, _, donor = min(choices, key=lambda item: item[:2])
        row["irrelevant_evidence"] = donor["gold_evidence"]
        row["irrelevant_donor_id"] = donor["sample_id"]
        row["irrelevant_evidence_ids"] = donor["gold_evidence_ids"]
        row["irrelevant_review"] = "automatic_topic_disjoint_length_match"


def prepare_evidence(destination, fetch=False, raw=RAW):
    manifest = destination.with_suffix(".manifest.json")
    if destination.is_file() and manifest.is_file():
        current = read_json(manifest)
        if current["sha256"] == file_digest(destination):
            return current
    sources = require_sources(EVIDENCE_FILES, fetch, raw)
    candidates = fever_candidates(raw)
    wiki = load_wiki(raw / "wiki-pages.zip", candidates)
    selected, exclusions = select_fever(candidates, wiki, {"test": 600, "development": 100})
    match_irrelevant(selected)
    write_parquet(destination, selected)
    audit_columns = ("sample_id", "split", "claim", "gold_label", "gold_evidence", "gold_evidence_ids",
                     "irrelevant_evidence", "irrelevant_donor_id", "irrelevant_evidence_ids", "irrelevant_review")
    audit = [{key: row[key] for key in audit_columns} for row in selected]
    write_parquet(destination.with_suffix(".evidence-audit.parquet"), audit)

    def write_audit(path):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=audit_columns)
            writer.writeheader()
            writer.writerows(audit)

    atomic_write(destination.with_suffix(".evidence-audit.csv"), write_audit)
    result = {"version": DATA_VERSION, "sources": sources, "candidate_count": len(candidates),
              "counts": dict(Counter(f"{row['split']}/{row['gold_label']}" for row in selected)),
              "groups": len({row["group_id"] for row in selected}),
              "exclusions_during_selection": dict(exclusions), "rows": len(selected),
              "selection": "hash seed 42; balanced labels in alternation; test first; unique claims; disjoint source pages across splits; connected page clusters within splits",
              "max_claims_per_page": MAX_CLAIMS_PER_PAGE,
              "groups_by_split": {split: len({row["group_id"] for row in selected if row["split"] == split})
                                  for split in ("test", "development")},
              "irrelevance": "automatic lexical disjointness and length matching; human review not assumed",
              "sha256": file_digest(destination)}
    write_json(manifest, result)
    return result
