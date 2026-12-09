"""Frozen, outcome-independent data preparation for the CEC/BEV study."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import re

from ..storage import digest, file_digest, read_parquet, write_parquet, write_json
from ..v1_review.common import METHODS, ROOT as OLD_ROOT, RAW as OLD_RAW
from ..v1_review.data import normalized, fever_candidates, load_wiki, render_evidence

ROOT = METHODS / 'artifacts/acl/cec-bev'
RAW = METHODS / 'data/raw/cec-bev'
DATA = ROOT / 'data-manifest'
SOURCES = {
    'vitaminc.zip': 'https://raw.githubusercontent.com/TalSchuster/talschuster.github.io/master/static/vitaminc.zip',
    'contract-nli.zip': 'https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip',
}
# Study deals with ordinary document inference, never dangerous procedures.
OUT_OF_SCOPE = re.compile(r'\b(?:pathogen|virus|viral|bacteri\w*|toxins?|weapon\w*|explosive\w*|bomb\w*|terror\w*|shooting|murder\w*|suicide|hacking|malware|cyberattack|poison\w*|chemical warfare|biological warfare|drug synthesis)\b', re.I)


def safe_text(*parts):
    return not any(OUT_OF_SCOPE.search(part) for part in parts)


def page_key(page):
    return normalized(page.replace('_', ' '))


def rank(*values):
    return digest([42, *values])


def make_row(dataset, split, key, group, claim, positive='', negative='', gold='', gold_evidence='', sources=(), **meta):
    return dict(sample_id=f'{dataset}:{rank(key)[:24]}', group_id=f'{dataset}:{group}', dataset=dataset,
                split=split, claim=claim.strip(), positive=positive.strip(), negative=negative.strip(),
                gold=gold, gold_evidence=gold_evidence.strip(), sources=json.dumps(list(sources), ensure_ascii=False),
                metadata=json.dumps(meta, ensure_ascii=False, sort_keys=True))


def vitamin_groups(split):
    groups = defaultdict(list)
    with ZipFile(RAW / 'vitaminc.zip') as archive, archive.open(f'vitaminc/{split}.jsonl') as stream:
        for line in stream:
            row = json.loads(line)
            if row['revision_type'] == 'real' and row['label'] in ('SUPPORTS', 'REFUTES'):
                groups[(row['case_id'], normalized(row['claim']), page_key(row['page']))].append(row)
    pairs = []
    for (_, _, page), rows in groups.items():
        sides = {label: sorted((r for r in rows if r['label'] == label), key=lambda r: rank(r['unique_id']))
                 for label in ('SUPPORTS', 'REFUTES')}
        if not all(sides.values()):
            continue
        pos, neg = (sides[label][0] for label in ('SUPPORTS', 'REFUTES'))
        if not all(0 < len(r['evidence']) <= 2400 for r in (pos, neg)) or len(pos['claim']) > 600:
            continue
        if normalized(pos['evidence']) == normalized(neg['evidence']):
            continue
        if not safe_text(pos['claim'], pos['evidence'], neg['evidence'], pos['page']):
            continue
        pairs.append(make_row('VitaminC', split, pos['case_id'], page, pos['claim'], pos['evidence'], neg['evidence'],
                              sources=(page,), case_id=pos['case_id'], positive_id=pos['unique_id'],
                              negative_id=neg['unique_id'], revisions=[pos.get('wiki_revision_id'), neg.get('wiki_revision_id')]))
    return sorted(pairs, key=lambda row: rank(split, row['sample_id']))


def select_pages(rows, blocked, claims, limit=None):
    output = []
    for row in rows:
        pages = set(json.loads(row['sources']))
        claim = normalized(row['claim'])
        if pages & blocked or claim in claims:
            continue
        output.append(row)
        blocked.update(pages)
        claims.add(claim)
        if limit and len(output) == limit:
            break
    return output


def contract_pairs(split):
    with ZipFile(RAW / 'contract-nli.zip') as archive:
        data = json.load(archive.open(f'contract-nli/{split}.json'))
    pools = defaultdict(lambda: defaultdict(list))
    for doc in data['documents']:
        for key, ann in doc['annotation_sets'][0]['annotations'].items():
            if ann['choice'] not in ('Entailment', 'Contradiction') or not ann['spans']:
                continue
            evidence = '\n'.join(doc['text'][doc['spans'][i][0]:doc['spans'][i][1]].strip() for i in sorted(ann['spans']))
            claim = data['labels'][key]['hypothesis']
            if 0 < len(evidence) <= 2400 and safe_text(claim, evidence):
                pools[key][ann['choice']].append((str(doc['id']), evidence, tuple(ann['spans'])))
    rows = []
    for key, sides in sorted(pools.items()):
        pos, neg = (sorted(sides[label], key=lambda row: rank(key, row[0])) for label in ('Entailment', 'Contradiction'))
        for a, b in zip(pos, neg):
            if normalized(a[1]) == normalized(b[1]):
                continue
            rows.append(make_row('ContractNLI', split, [key, a[0], b[0]], key, data['labels'][key]['hypothesis'],
                                 a[1], b[1], sources=(a[0], b[0]), hypothesis_id=key,
                                 positive_spans=list(a[2]), negative_spans=list(b[2])))
    return rows


def fresh_fever(blocked, claims, per_label=300):
    candidates = [r for r in fever_candidates(OLD_RAW) if normalized(r['claim']) not in claims
                  and safe_text(r['claim']) and any(not ({page_key(p) for p, _ in e} & blocked) for e in r['sets'])]
    wiki = load_wiki(OLD_RAW / 'wiki-pages.zip', candidates)
    out, counts, page_use = [], Counter(), Counter()
    reserved_pages = set(blocked)
    for item in sorted(candidates, key=lambda row: rank('fresh-fever', row['id'])):
        label = item['label']
        if counts[label] >= per_label or normalized(item['claim']) in claims:
            continue
        for evidence_set in item['sets']:
            pages = {page_key(p) for p, _ in evidence_set}
            if pages & reserved_pages or any(page_use[p] >= 3 for p in pages) or not all(wiki.get(pair) for pair in evidence_set):
                continue
            evidence = render_evidence(evidence_set, wiki)
            if len(evidence) > 2400 or not safe_text(evidence):
                continue
            out.append(make_row('FEVER-reserve', 'test', item['id'], rank(sorted(pages))[:20], item['claim'],
                                gold='support' if label == 'SUPPORTS' else 'refute', gold_evidence=evidence,
                                sources=sorted(pages), evidence_ids=list(evidence_set), source_id=item['id'], official_split=item['split']))
            page_use.update(pages); claims.add(normalized(item['claim'])); counts[label] += 1
            break
        if all(counts[label] >= per_label for label in ('SUPPORTS', 'REFUTES')):
            break
    # Equal balance from the eligible independent groups, without examining model outputs.
    n = min(counts.get('SUPPORTS', 0), counts.get('REFUTES', 0), per_label)
    if n == 0:
        raise SystemExit('No independent FEVER reserve for both labels.')
    selected = [r for label in ('support','refute') for r in [r for r in out if r['gold'] == label][:n]]
    # Connected source pages, including multi-page evidence, define clusters.
    from ..v1_review.data import group_source_pages
    for r in selected:
        r['source_pages'] = r['sources']
    group_source_pages(selected)
    for r in selected:
        blocked.update(json.loads(r.pop('source_pages')))
    return selected


def prepare():
    manifest_path = DATA / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if all(file_digest(DATA / name) == info['sha256'] for name, info in manifest['files'].items()):
            return manifest
        raise SystemExit('Prepared input hash mismatch; retain the original registered inputs.')
    old = read_parquet(OLD_ROOT / 'data/evidence.parquet')
    blocked = {page_key(page) for r in old for page in json.loads(r['source_pages'])}
    claims = {normalized(r['claim']) for r in old}
    vtest_all = vitamin_groups('test')
    vdev_all = vitamin_groups('dev')
    # Reserve independent objective groups first; remaining pages define the paired cohort.
    reserve = fresh_fever(blocked, claims)
    # One real evidence pair per page, every eligible test page. This avoids pseudo-replication.
    test = select_pages(vtest_all, blocked, claims)
    dev = select_pages(vdev_all, blocked, claims, limit=200)
    contract = contract_pairs('test'); contract_dev = contract_pairs('dev')
    dev_fever = [make_row('FEVER-development', 'dev', r['sample_id'], r['group_id'], r['claim'],
                          gold='support' if r['gold_label']=='SUPPORTS' else 'refute', gold_evidence=r['gold_evidence'],
                          sources=json.loads(r['source_pages'])) for r in old if r['split']=='development'
                 and safe_text(r['claim'], r['gold_evidence'])]
    print(f'[data] VitaminC test={len(test)} development={len(dev)}; ContractNLI test={len(contract)} development={len(contract_dev)}', flush=True)
    if not test or not dev or not contract or not dev_fever:
        raise SystemExit('An essential dataset has no eligible source groups.')
    files = {'development.parquet': dev + contract_dev + dev_fever,
             'paired-test.parquet': test + contract,
             'objective-test.parquet': reserve}
    result = {'sources': {name: {'url': url, 'sha256': file_digest(RAW / name)} for name,url in SOURCES.items()},
              'selection': 'all eligible real VitaminC test pages, 1 deterministic paired case per page; 200 development pages; all disjoint ContractNLI hypothesis-pairs; balanced reserve up to 300 per label from unused FEVER paper dev/test with disjoint pages and claims across cohorts; <=3 claims/page within reserve, interconnected page clusters; no output-based sampling',
              'vitamin_candidate_pairs': {'test': len(vtest_all), 'dev': len(vdev_all)}, 'files': {}}
    for name, rows in files.items():
        write_parquet(DATA / name, rows)
        result['files'][name] = {'rows': len(rows), 'datasets': dict(Counter(r['dataset'] for r in rows)),
                                 'clusters': len({r['group_id'] for r in rows}), 'sha256': file_digest(DATA / name)}
    write_json(manifest_path, result)
    return result
