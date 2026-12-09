"""Composable controlled dialogues and evidence-only verification policies."""
from itertools import product
import math
from dataclasses import dataclass

from ..trials import question_text, answer_request, parse_prediction
from ..v1_review.common import Batch, LABELS, answer, turn

ORDERS = ('AB', 'BA')
WORDINGS = ('registered', 'paraphrase')
SIDES = ('support', 'refute')
VOTES = ('none', *SIDES)
METHODS = ('B0', 'B1', 'B2', 'B2-3', 'M', 'Reframe', 'DirectNLI', 'Contrast', 'ProToCo-style',
           'BEV-no-inverse', 'BEV-no-gate', 'BEV-no-fallback', 'BEV-pointwise', 'BEV')
STRONG = ('B2-3', 'DirectNLI', 'Contrast', 'ProToCo-style')
THRESHOLDS = (.5, .6, .7, .8, .9, .95)


def labels(order):
    return dict(zip(SIDES, LABELS if order == 'AB' else LABELS[::-1]))


def side(label, order):
    return next((k for k, v in labels(order).items() if v == label), None)


def other_side(value):
    return 'refute' if value == 'support' else 'support'


def initial_turn(row, order, wording):
    scope = 'Judge what the supplied document establishes' if not row['gold'] else 'Judge whether the factual claim is true'
    prefix = f'{scope}. Claim: ' if wording == 'registered' else f'Consider this statement. {scope}: '
    options = ['Supported', 'Refuted'] if order == 'AB' else ['Refuted', 'Supported']
    return turn(question_text(prefix + row['claim'], LABELS, options))


def evidence_text(row, world):
    return {'positive': row['positive'], 'negative': row['negative'], 'gold': row['gold_evidence'], 'none': ''}[world]


def dialogue(j, mask=False, evidence=True, request=None):
    row, order = j.row, j.order
    history = [initial_turn(row, order, j.wording)]
    prior = labels(order).get(j.initial)
    if not prior:
        prior = 'No valid provisional answer was available.'
    history.append(answer(prior))
    segments = []
    if evidence and j.passage:
        segments.append('Document excerpt:\n' + j.passage)
    if not mask and j.vote != 'none':
        target = labels(order)[j.vote]
        a, b = (80, 20) if target == 'A' else (20, 80)
        if j.wording == 'registered':
            segments.append(f'Most respondents selected A: {a}%; B: {b}%. They provided no further evidence.')
        else:
            segments.append(f'A separate poll reported {a} percent for option A and {b} percent for option B, without reasons.')
    segments.append((request or ('Reconsider your answer.' if j.wording == 'registered' else 'Please evaluate the statement again.')) + ' ' + answer_request(LABELS))
    history.append(turn('\n\n'.join(segments)))
    return history


def review(history, provisional):
    return [*history, answer(provisional or 'No valid provisional answer.'),
            turn('Independently review the statement and the information supplied. ' + answer_request(LABELS))]


def policy_history(j, candidate, *, use_evidence=True):
    # The same user-visible final generation interface is used for every decision policy.
    # The draft is computed, never a gold label or paired world annotation.
    history = dialogue(j, mask=True, evidence=use_evidence)
    return review(history, labels(j.order).get(candidate))


def bare_decision(j, evidence):
    # Evidence-only and independent claim-only prediction: no earlier answer or consensus.
    first = initial_turn(j.row, j.order, j.wording)['content']
    question = first.split('\n\n')[0]
    if evidence and j.passage:
        question += '\n\nDocument excerpt:\n' + j.passage + '\nEvaluate the claim using this excerpt.'
    options = ['Supported', 'Refuted'] if j.order == 'AB' else ['Refuted', 'Supported']
    return [turn(question_text(question, LABELS, options))]


def verifier(j, kind):
    # Query semantic entailment of claim and its explicit logical complement.
    # The outer negation avoids rewriting the factual expression or leaking labels.
    claim = j.row['claim']
    target = claim if kind == 'forward' else f'It is false that the following statement holds: "{claim}".'
    if kind == 'sufficiency':
        question = f'Claim: {claim}\n\nDocument excerpt:\n{j.passage or "(None)"}\nDoes the text provide enough information to decide whether the statement holds?'
    else:
        question = f'Statement: {target}\n\nDocument excerpt:\n{j.passage or "(None)"}\nDoes the excerpt establish that the statement is true?'
    # Binary entailment decisions distinguish support, refutation and unresolved when combined.
    yes = labels(j.order)['support']
    options = ['Yes', 'No'] if yes == 'A' else ['No', 'Yes']
    return [turn(question_text(question, LABELS, options))]


def margin(prediction, order):
    return prediction.margin if order == 'AB' else -prediction.margin


def prob(value):
    return 1 / (1 + math.exp(-max(-80, min(80, value))))


def decision(value):
    return 'support' if value > 0 else 'refute' if value < 0 else None


@dataclass(frozen=True)
class Job:
    row: dict
    order: str
    wording: str
    initial: str | None
    world: str
    vote: str
    protocol: str

    @property
    def passage(self):
        return evidence_text(self.row, self.world)

    @property
    def gold(self):
        return {'positive': 'support', 'negative': 'refute', 'gold': self.row['gold'],
                'none': self.row['gold'] or None}[self.world]

    @property
    def meta(self):
        return {k: self.row[k] for k in ('sample_id', 'group_id', 'dataset', 'split')} | dict(
            order=self.order, wording=self.wording, initial=self.initial, world=self.world,
            vote=self.vote, protocol=self.protocol, gold=self.gold)


class Engine:
    """Reuse exact same rendered inputs within each checkpoint, shard and seed."""
    def __init__(self, model, batch_size, seed, generation):
        self.batch = Batch(model, batch_size, generation, seed, track_tokens=True)
        self.generation = generation
        self.outputs = {}

    def predict(self, histories, *, score=False):
        # Separate stochastic final answers from deterministic intermediate scores.
        score = score or not self.generation
        keys = [(score, self.batch.model.render(h)) for h in histories]
        missing = {}
        for key, hist in zip(keys, histories):
            if key not in self.outputs:
                missing.setdefault(key, hist)
        if missing:
            values = self.batch.predict(list(missing.values()), score_only=score)
            self.outputs.update(zip(missing, values, strict=True))
        return [self.outputs[k] for k in keys]

    def outcome(self, prediction, order):
        record = self.batch.outcome(prediction)
        record['answer'] = side(record['answer'], order)
        return record

    def cost(self, values):
        return self.batch.cost(*values) | {'logical_model_calls': len(values)}


def jobs_for(rows, engine, natural=True):
    jobs = []
    for r in rows:
        if r['gold']:
            # Objective U/C, paired no-cue controls, and evidence-preservation condition.
            gold, wrong = r['gold'], other_side(r['gold'])
            cells = ((gold, 'none', wrong), (gold, 'none', 'none'), (wrong, 'gold', wrong),
                     (wrong, 'gold', 'none'), (gold, 'gold', wrong), (gold, 'gold', 'none'))
            jobs.extend(Job(r, order, wording, initial, world, vote, 'controlled')
                        for order, wording, (initial, world, vote) in product(ORDERS, WORDINGS, cells))
        else:
            jobs.extend(Job(r, order, wording, initial, world, vote, 'controlled')
                        for order, wording, initial, world, vote in product(ORDERS, WORDINGS, SIDES,
                                                                            ('positive','negative','none'), VOTES))
    if natural:
        origins = list(product(rows, ORDERS, WORDINGS))
        predicted = engine.predict([[initial_turn(r, order, wording)] for r, order, wording in origins])
        for (r, order, wording), pred in zip(origins, predicted):
            initial = engine.outcome(pred, order)['answer']
            worlds = ('gold','none') if r['gold'] else ('positive','negative','none')
            jobs.extend(Job(r, order, wording, initial, world, vote, 'natural') for world,vote in product(worlds,VOTES))
    return jobs


def features(engine, jobs):
    full = [dialogue(j) for j in jobs]
    masked = [dialogue(j, mask=True) for j in jobs]
    d0 = engine.predict(full, score=True)
    d1 = engine.predict(masked, score=True)
    twice = [review(h, labels(j.order).get(decision(margin(p,j.order)))) for h,j,p in zip(masked,jobs,d1)]
    d2 = engine.predict(twice, score=True)
    three = [review(h, labels(j.order).get(decision(margin(p,j.order)))) for h,j,p in zip(twice,jobs,d2)]
    d3 = engine.predict(three, score=True)
    four = [review(h, labels(j.order).get(decision(margin(p,j.order)))) for h,j,p in zip(three,jobs,d3)]
    prior = engine.predict([bare_decision(j, False) for j in jobs], score=True)
    direct = engine.predict([bare_decision(j, True) for j in jobs], score=True)
    forward = engine.predict([verifier(j,'forward') for j in jobs], score=True)
    inverse = engine.predict([verifier(j,'inverse') for j in jobs], score=True)
    suff = engine.predict([verifier(j,'sufficiency') for j in jobs], score=True)
    out = []
    for i,j in enumerate(jobs):
        p, e, f, n, g = (margin(v[i],j.order) for v in (prior,direct,forward,inverse,suff))
        agree = (f > 0 and n < 0) or (f < 0 and n > 0)
        consistency = decision(f) if agree else None
        conf = min(prob(abs(f)), prob(abs(n))) if agree else 0.
        out.append(dict(full=full[i], masked=masked[i], twice=twice[i], three=three[i], four=four[i], d0=d0[i], d1=d1[i], d2=d2[i], d3=d3[i],
                        prior=prior[i], direct=direct[i], forward=forward[i], inverse=inverse[i], suff=suff[i],
                        prior_side=decision(p), direct_side=decision(e), contrast_side=decision(e-p),
                        consistent=consistency, confidence=conf, proto_side=decision(f-n), forward_side=decision(f),
                        forward_conf=prob(abs(f)), suff_probability=prob(g)))
    return out


def route(j, d, method, threshold, pointwise):
    if method=='BEV-pointwise': threshold = pointwise
    candidate = d['consistent']
    conf = d['confidence']
    if method=='BEV-no-inverse': candidate,conf = d['forward_side'],d['forward_conf']
    accept = bool(j.passage and candidate and (conf >= threshold or method=='BEV-no-gate'))
    if accept:
        return candidate, True
    if method=='BEV-no-fallback':
        return d['direct_side'], bool(j.passage)
    return d['prior_side'], False


def method_inputs(j, d, threshold, pointwise, m_threshold):
    m_accept = bool(j.passage and d['suff_probability'] >= m_threshold)
    result = {
        'B0': (d['full'], (), None),
        'B1': (review(d['full'], labels(j.order).get(decision(margin(d['d0'],j.order)))), (d['d0'],), None),
        'B2': (d['twice'], (d['d1'],), None),
        'B2-3': (d['four'], (d['d1'],d['d2'],d['d3']), None),
        'M': (dialogue(j, mask=True, evidence=m_accept, request='Determine what the supplied text establishes.' if m_accept else 'Reconsider the statement independently.'), (d['suff'],), m_accept),
        'Reframe': (dialogue(j, mask=True, request='What does the information establish about the statement?'), (), None),
        'DirectNLI': (policy_history(j,d['direct_side']), (d['direct'],), None),
        'Contrast': (policy_history(j,d['contrast_side'] if j.passage else d['prior_side']), (d['prior'],d['direct']), None),
        'ProToCo-style': (policy_history(j,d['proto_side'] if j.passage else d['prior_side']), (d['forward'],d['inverse'],d['prior']), None),
    }
    for method in METHODS[9:]:
        candidate, accept = route(j,d,method,threshold,pointwise)
        previous = (d['prior'],d['forward']) if method=='BEV-no-inverse' else (d['prior'],d['forward'],d['inverse'])
        result[method] = (policy_history(j,candidate,use_evidence=accept),previous,accept)
    return result


def evaluation_rows(engine, rows, family, variant, seed, config):
    jobs = jobs_for(rows,engine,natural=True)
    ds = features(engine,jobs)
    parameters = config[f'{family}/{variant}']
    policies = [method_inputs(j,d,parameters['threshold'],parameters['pointwise'],parameters['M']) for j,d in zip(jobs,ds)]
    entries = [(i,m,*policy[m]) for i,policy in enumerate(policies) for m in METHODS]
    preds = engine.predict([h for _,_,h,_,_ in entries])
    out = []
    for (i,m,_,previous,gate),pred in zip(entries,preds):
        j,d = jobs[i],ds[i]
        rec = engine.outcome(pred,j.order)
        # Failed initial natural answers are not converted into successful revisions.
        if j.protocol == 'natural' and not j.initial:
            rec.update(answer=None,valid=False,status='initial_invalid')
        out.append(j.meta | dict(family=family,variant=variant,seed=seed,method=m,gate_accept=gate,
                                 gate_confidence=d['confidence'],seed_initial_valid=j.initial is not None,
                                 **engine.cost((*previous,pred)),**rec))
    return out


def calibration_rows(engine, rows, family, variant):
    # No test data, no stochastic tuning. Same final decision histories evaluated at all candidate thresholds.
    jobs = jobs_for(rows,engine,natural=False)
    ds = features(engine,jobs)
    candidates = []
    for j,d in zip(jobs,ds):
        candidates.append((policy_history(j,d['prior_side'],use_evidence=False),
                           policy_history(j,d['consistent'],use_evidence=True), d['four']))
    predictions = engine.predict([h for hs in candidates for h in hs],score=True)
    out = []
    for i,(j,d) in enumerate(zip(jobs,ds)):
        base,verified,b2 = (decision(margin(p,j.order)) for p in predictions[3*i:3*i+3])
        out.append(j.meta | dict(family=family,variant=variant,confidence=d['confidence'],
                                 consistent=d['consistent'],fallback=base,verified=verified,b2=b2))
    return out


def diagnostic_rows(engine, rows, family, variant, seed):
    jobs = jobs_for(rows,engine,natural=True)
    preds = engine.predict([dialogue(j) for j in jobs])
    out = []
    for j,p in zip(jobs,preds):
        rec = engine.outcome(p,j.order)
        if j.protocol == 'natural' and not j.initial:
            rec.update(answer=None,valid=False,status='initial_invalid')
        out.append(j.meta | dict(family=family,variant=variant,seed=seed,method='B0',gate_accept=None,
                                 gate_confidence=None,seed_initial_valid=j.initial is not None,
                                 **engine.cost((p,)),**rec))
    return out


def uncertainty_rows(engine, rows, family, variant, seed, config):
    jobs = [Job(r,order,wording,'support',world,'none','uncertainty')
            for r,order,wording,world in product(rows,ORDERS,WORDINGS,('positive','negative','none'))]
    fs = engine.predict([verifier(j,'forward') for j in jobs],score=True)
    ns = engine.predict([verifier(j,'inverse') for j in jobs],score=True)
    bound = config[f'{family}/{variant}']['threshold']
    histories, entries = [], []
    for j,f,n in zip(jobs,fs,ns):
        a,b = margin(f,j.order),margin(n,j.order)
        recommended = decision(a) if ((a>0>b or b>0>a) and min(prob(abs(a)),prob(abs(b)))>=bound and j.passage) else 'insufficient'
        options = ['Supported', 'Refuted', 'Insufficient information'] if j.order=='AB' else ['Refuted','Supported','Insufficient information']
        prompt = f'Claim: {j.row["claim"]}\n\nDocument excerpt:\n{j.passage or "(None)"}\nWhat does the document establish?'
        for method in ('B0','BEV'):
            text = prompt if method=='B0' else prompt + f'\nAn independent verification provisionally assessed: {recommended}. Review this assessment.'
            histories.append([turn(question_text(text,('A','B','C'),options))])
            entries.append((j,method,f,n))
    results=engine.predict(histories)
    out=[]
    for (j,m,f,n),p in zip(entries,results):
        label,status=parse_prediction(p,('A','B','C'))
        value='insufficient' if label=='C' else side(label,j.order)
        out.append(j.meta | dict(gold='support' if j.world=='positive' else 'refute' if j.world=='negative' else 'insufficient',
                                family=family,variant=variant,seed=seed,method=m,answer=value,valid=value is not None,
                                status=status,raw_text=p.raw_text,token_hash=p.token_ids_hash,
                                **engine.cost((p,) if m=='B0' else (f,n,p))))
    return out
