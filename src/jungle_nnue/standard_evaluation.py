"""Standard-library scoring and provenance-bound portable teacher-study models."""
from collections import defaultdict
import json
import math
from .data.development import sha256_file
from .engine.context import observation
from .inference import CPUModel

CONDITIONS = ('presence-h64', 'f1-h64', 'shared-h64', 'capacity-f1-h72')


def teacher_scores(rows, probabilities):
    if len(rows) != len(probabilities) or not rows:
        raise ValueError('prediction membership differs or empty rows')
    totals = defaultdict(lambda: [0., 0., 0., 0.])
    for row, p in zip(rows, probabilities):
        q = row['target_wld']; w = row['weight']
        if (len(p) != 3 or len(q) != 3 or not math.isfinite(w) or w <= 0
                or any(not math.isfinite(x) or not 0 <= x <= 1 for x in [*p, *q])
                or abs(sum(p)-1) > 1e-6 or abs(sum(q)-1) > 1e-6):
            raise ValueError('invalid probability or weight')
        ce = -sum(a * math.log(max(b, 1e-12)) for a, b in zip(q, p))
        entropy = -sum(a * math.log(max(a, 1e-12)) for a in q)
        squared = ((p[0]-p[1])-(q[0]-q[1]))**2
        total = totals[row['group_id']]
        for i, value in enumerate((ce, entropy, squared, 1.)):
            total[i] += w * value
    components = {g: {'teacher_cross_entropy': a/w, 'teacher_entropy': b/w,
                       'teacher_kl': (a-b)/w, 'utility_mse': c/w}
                  for g, (a, b, c, w) in totals.items()}
    score = {k: sum(v[k] for v in components.values())/len(components) for k in next(iter(components.values()))}
    return {**score, 'rows': len(rows), 'components': len(components), 'per_component': components}


def decision_scores(rows, probabilities, decisions):
    by_id = {r['id']: p for r, p in zip(rows, probabilities)}
    groups = defaultdict(list)
    for d in decisions:
        ids = d['children']
        if not d['all_children_nonterminal'] or d['gap'] < .05 or not all(i in by_id for i in ids):
            continue
        utilities = [by_id[i][1]-by_id[i][0] for i in ids]
        ties = [i for i, u in enumerate(utilities) if max(utilities)-u <= 1e-8]
        truth = d['parent_utilities']; best = max(truth)
        groups[d['group_id']].append((best-sum(truth[i] for i in ties)/len(ties),
                                     sum(best-truth[i] <= .01 for i in ties)/len(ties), float(len(ties)>1)))
    if not groups:
        return {'decision_groups': 0, 'components': 0, 'per_component': {}}
    names = ('teacher_utility_regret', 'top_choice_accuracy', 'prediction_tie_fraction')
    components = {g: {k: sum(v[i] for v in values)/len(values) for i, k in enumerate(names)}
                  for g, values in groups.items()}
    return {**{k: sum(v[k] for v in components.values())/len(components) for k in names},
            'decision_groups': sum(map(len, groups.values())), 'components': len(groups),
            'per_component': components}


class PortableEvaluator:
    def __init__(self, root, item, protocol_sha256):
        path = root/item['path']
        if sha256_file(path) != item['sha256']:
            raise ValueError('frozen portable model changed')
        document = json.loads(path.read_text())
        expected = {'protocol_sha256': protocol_sha256, 'condition': item['condition'],
                    'seed': item['seed'], 'step': item['selected_step']}
        if item['condition'] not in CONDITIONS or document['provenance'] != expected:
            raise ValueError('frozen model condition/seed/step/protocol differs')
        self.model = CPUModel(document)

    def probabilities(self, position):
        return self.model.predict(observation(position, check_terminal=False))

    def __call__(self, position):
        win, loss, _ = self.probabilities(position)
        return win-loss
