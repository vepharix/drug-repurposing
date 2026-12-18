"""Repeat evidence-budget and graph-structure comparisons with paired draws."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation import write_json

from src.graph import GROUPS, budget_design, rewire_bipartite, with_additions
from .study import Experiment


FOCUS = ('target', 'expression')
GLOBAL = ('CbG', 'DaG', 'GpPW')
METRICS = ('recall_at_20', 'ap', 'zero_training_drug_recall_at_20')


def budget_comparisons(exp, audit):
    pairs = []
    for draw in exp.args.draws:
        base, graphs, budgets = budget_design(exp.kg, draw, exp.args.budget_fractions)
        base_graph = exp.kg.prepare(base, exp.device)
        baseline = f'budget_base:{draw}'
        exp.fit_arm(baseline, 'fusion', base_graph)
        for budget in budgets:
            random = f'random:{draw}:{budget}'
            exp.fit_arm(random, 'fusion', exp.kg.prepare(graphs[f'random:{budget}'], exp.device, base_graph))
            for group in FOCUS:
                original = graphs[f'{group}:{budget}']
                observed = f'{group}:{draw}:{budget}'
                control = f'{group}_rewired:{draw}:{budget}'
                rewired = {}
                for i, relation in enumerate(GROUPS[group]):
                    background = base.get(relation)
                    prefix = 0 if background is None else len(background)
                    if relation not in original or len(original[relation]) == prefix:
                        continue
                    added = original[relation][prefix:]
                    rewired[relation], stats = rewire_bipartite(added, draw + 106 + i, background)
                    audit.append(dict(stats, arm=control, relation=relation, draw=draw, budget=budget))
                exp.fit_arm(observed, 'fusion', exp.kg.prepare(original, exp.device, base_graph))
                exp.fit_arm(control, 'fusion', exp.kg.prepare(with_additions(base, rewired), exp.device, base_graph))
                for question, reference in [('total', baseline), ('structure', control), ('vs_random', random)]:
                    pairs.append((f'{group}_{question}', draw, budget, observed, reference))
    return pairs


def global_comparisons(exp, expanded, audit):
    pairs = []
    for kind in ('popularity', 'text'):
        exp.fit_arm('reference', kind, None)
    for draw in exp.args.draws:
        shuffled = {}
        for i, relation in enumerate(GLOBAL):
            shuffled[relation], stats = rewire_bipartite(exp.kg.edges[relation], draw + i)
            audit.append(dict(stats, arm='global', relation=relation, draw=draw, budget=None))
        relation_sets = {relation: (relation,) for relation in GLOBAL}
        relation_sets['joint'] = GLOBAL
        for group, relations in relation_sets.items():
            key = f'global_{group}:{draw}'
            wiring = dict(exp.kg.edges)
            wiring.update({relation: shuffled[relation] for relation in relations})
            exp.fit_arm(key, 'fusion', exp.kg.prepare(wiring, exp.device, expanded))
            pairs.append((f'global_{group}', draw, 0, 'expanded', key))
    return pairs


def paired_summary(frame, pairs, dest):
    test = frame[(frame.partition == 'test') & (frame.model == 'fusion')]
    observations = []
    keys = ['fold', 'seed', 'disease']
    for comparison, draw, budget, left, right in pairs:
        a = test[test.arm == left].set_index(keys)[list(METRICS)].sort_index()
        b = test[test.arm == right].set_index(keys)[list(METRICS)].sort_index()
        if a.empty or not a.index.equals(b.index) or a.index.has_duplicates:
            raise ValueError(f'Unpaired observations in {left} versus {right}')
        observations.append((a - b).reset_index().assign(comparison=comparison, draw=draw, budget=budget))
    labels = ['comparison', 'budget', 'metric']
    if not observations:
        return
    values = pd.concat(observations, ignore_index=True).melt(
        id_vars=['comparison', 'draw', 'budget', *keys], value_vars=METRICS,
        var_name='metric', value_name='delta').dropna(subset=['delta'])
    values.to_csv(dest / 'paired_observations.csv', index=False)
    values.groupby([*labels, 'draw', 'seed']).delta.agg(['mean', 'size']).to_csv(dest / 'paired_draws.csv')
    rng = np.random.default_rng(20261119)
    records = []
    for group, part in values.groupby(labels):
        disease = part.groupby('disease').delta.mean().to_numpy()
        draws = rng.choice(disease, size=(2000, len(disease)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        by_draw = part.groupby(['draw', 'seed']).delta.mean()
        records.append(dict(zip(labels, group), diseases=len(disease), mean_delta=disease.mean(),
                            descriptive_low=low, descriptive_high=high,
                            draw_seed_min=by_draw.min(), draw_seed_max=by_draw.max(),
                            draw_seed_repeats=len(by_draw)))
    pd.DataFrame(records).to_csv(dest / 'paired_contrasts.csv', index=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stages', nargs='+', choices=('budget', 'global', 'local'),
                        default=['budget', 'global', 'local'])
    parser.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 31, 47])
    parser.add_argument('--draws', type=int, nargs='+', default=[20261118, 20261119, 20261120])
    parser.add_argument('--budget-fractions', type=float, nargs='+', default=[.25, .5, .75, 1.])
    parser.add_argument('--epochs', type=int, default=96)
    parser.add_argument('--patience', type=int, default=9)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--cases-per-fold', type=int, default=9)
    parser.add_argument('--controls-per-case', type=int, default=3)
    args = parser.parse_args()
    for name in ('folds', 'seeds', 'draws'):
        values = getattr(args, name)
        if min(values) < 0 or len(set(values)) != len(values):
            parser.error(f'{name} must be unique nonnegative integers')
    if min(args.epochs, args.patience, args.width, args.cases_per_fold, args.controls_per_case) < 1:
        parser.error('Training and audit limits must be positive')
    if any(not 0 < fraction <= 1 for fraction in args.budget_fractions):
        parser.error('Budget fractions must be in (0, 1]')
    # Include the selected stages in the manifest even though the legacy runner allows staged reuse.
    args.confirmation_stages = sorted(set(args.stages))
    return args


def main():
    args = parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    exp = Experiment(args)
    pairs, audit = [], []
    if 'budget' in args.stages:
        pairs.extend(budget_comparisons(exp, audit))
    if {'global', 'local'}.intersection(args.stages):
        expanded = exp.kg.prepare(exp.kg.edges, exp.device)
        fits = exp.fit_arm('expanded', 'fusion', expanded)
        if 'global' in args.stages:
            pairs.extend(global_comparisons(exp, expanded, audit))
        if 'local' in args.stages:
            from .confirm_local import local_audit
            local_audit(exp, expanded, fits)
    frame = exp.results()
    frame.to_csv(exp.out / 'per_disease.csv', index=False)
    test = frame[frame.partition == 'test']
    test.groupby(['arm', 'model', 'disease'])[list(METRICS)].mean().groupby(
        ['arm', 'model']).mean().to_csv(exp.out / 'metrics.csv')
    write_json(exp.out / 'rewire_audit.json', audit)
    paired_summary(frame, pairs, exp.out)


if __name__ == '__main__':
    main()
