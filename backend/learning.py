"""Small, inspectable implementations for the syllabus teaching labs."""
from itertools import product, combinations
import numpy as np


def concept_lab(frame):
    """Enumerate a finite hypothesis space; retain every consistent hypothesis.

    This is list-then-eliminate, from which the S/G version-space boundaries
    are computed exactly. Conflicting labels intentionally produce an empty VS.
    """
    rows = list(zip(np.where(frame.DISTANCE <= 100, 'near', 'far'),
                    np.where(frame.FREQUENCY <= 40, 'low', 'high'), frame.FUEL))
    domains = [sorted(set(row[i] for row in rows)) for i in range(3)]
    hypotheses = list(product(*[d + ['?'] for d in domains]))
    def covers(h, x):
        return all(a == '?' or a == b for a, b in zip(h, x))
    def general(a, b):
        return all(x == '?' or x == y for x, y in zip(a, b))
    specific = None
    trace = []
    # A mixed sample exposes the limitations of conjunctive concepts.
    sample = frame.sample(24, random_state=42)
    for idx, row in sample.iterrows():
        x = ('near' if row.DISTANCE <= 100 else 'far',
             'low' if row.FREQUENCY <= 40 else 'high', row.FUEL)
        if row.STATUS:
            specific = list(x) if specific is None else [a if a == b else '?' for a, b in zip(specific, x)]
        hypotheses = [h for h in hypotheses if covers(h, x) == bool(row.STATUS)]
        s = [h for h in hypotheses if not any(h != other and general(h, other) for other in hypotheses)]
        g = [h for h in hypotheses if not any(h != other and general(other, h) for other in hypotheses)]
        trace.append({'input': x, 'label': int(row.STATUS), 'find_s': specific,
                      'remaining': len(hypotheses), 'S': s, 'G': g})
    return {'features': ['Distance bin', 'Frequency bin', 'Fuel'], 'trace': trace,
            'note': 'Find-S ignores negatives. Exact S/G boundaries come from finite list-then-eliminate. An empty version space means this conjunctive language cannot fit the observed labels.'}


def apriori(frame, min_support=0.12):
    transactions = []
    for row in frame.itertuples():
        transactions.append(frozenset([f'fuel={row.FUEL}',
            'distance=near' if row.DISTANCE <= 100 else 'distance=far',
            'frequency=low' if row.FREQUENCY <= 40 else 'frequency=high',
            'airflow=high' if row.AIRFLOW >= 5 else 'airflow=low', f'extinguished={row.STATUS}']))
    items = sorted(set().union(*transactions))
    support = {}
    level = {frozenset([i]) for i in items}
    for size in range(1, 4):
        frequent = set()
        for candidate in level:
            value = sum(candidate <= t for t in transactions) / len(transactions)
            if value >= min_support:
                support[candidate] = value
                frequent.add(candidate)
        level = {a | b for a in frequent for b in frequent if len(a | b) == size + 1
                 and all(frozenset(c) in frequent for c in combinations(a | b, size))}
    rules = []
    for itemset, sup in support.items():
        for outcome in ['extinguished=0', 'extinguished=1']:
            consequent = frozenset([outcome])
            antecedent = itemset - consequent
            if consequent <= itemset and antecedent and antecedent in support:
                confidence = sup / support[antecedent]
                rules.append({'if': sorted(antecedent), 'then': outcome, 'support': sup,
                              'confidence': confidence, 'lift': confidence / support[consequent]})
    return sorted(rules, key=lambda r: r['lift'], reverse=True)[:30]


def q_learning(frame):
    """Illustrative grid MDP. Rewards derive only from TRAINING observations.

    State=(distance bin, frequency bin); actions move to adjacent cells.
    This creates synthetic transitions, not a learned physical fire controller.
    """
    data = frame.assign(d=np.minimum((frame.DISTANCE // 40).astype(int), 4),
                        f=np.minimum((frame.FREQUENCY // 15).astype(int), 4))
    rewards = data.groupby(['d', 'f']).STATUS.mean()
    grid = np.full((5, 5), np.nan)
    for (d, f), value in rewards.items():
        grid[d, f] = value
    # Unobserved cells are penalized rather than presented as successful states.
    utility = np.where(np.isnan(grid), -1, 2 * grid - 1)
    q = np.zeros((25, 4))
    rng = np.random.default_rng(42)
    moves = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    history = []
    for episode in range(350):
        d, f = 4, 4
        total = 0
        for step in range(18):
            state = d * 5 + f
            action = int(rng.integers(4)) if rng.random() < max(.08, .9 * .99 ** episode) else int(q[state].argmax())
            dd, df = moves[action]
            nd, nf = int(np.clip(d + dd, 0, 4)), int(np.clip(f + df, 0, 4))
            reward = float(utility[nd, nf] - .08)
            q[state, action] += .2 * (reward + .9 * q[nd * 5 + nf].max() - q[state, action])
            total += reward
            d, f = nd, nf
        history.append(total)
    return {'rewards': [[None if np.isnan(v) else float(v) for v in row] for row in grid],
            'policy': q.argmax(axis=1).reshape(5, 5).tolist(), 'returns': history,
            'alpha': .2, 'gamma': .9, 'episodes': 350,
            'note': 'Synthetic adjacent-bin transitions; rewards are training-set extinction fractions pooled over fuels and sizes. This demonstrates Bellman updates, exploration and exploitation, not real fire dynamics.'}
