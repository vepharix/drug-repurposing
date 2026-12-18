"""Audit frozen rankings with path cuts, matched removals, and evidence restoration."""

from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.evaluation import digest, write_json

from src.graph import with_additions
from .interventions import PathIndex, rank_interval, remove_targets


RANK_BANDS = ((1, 5), (6, 20), (21, 100))


def matched_controls(targets, alternatives, bins, rng, count):
    pools = {target: [gene for gene in sorted(alternatives)
                      if np.abs(bins[gene] - bins[target]).max() <= 1] for target in targets}
    controls = set()
    for _ in range(count * 32):
        selected = set()
        for target in sorted(targets, key=lambda gene: (len(pools[gene]), gene)):
            pool = [gene for gene in pools[target] if gene not in selected]
            if not pool:
                break
            selected.add(int(rng.choice(pool)))
        else:
            controls.add(tuple(sorted(selected)))
            if len(controls) == count:
                break
    return sorted(controls)


def top20_fraction(interval):
    low, high = interval
    return max(0, min(high, 20) - low + 1) / (high - low + 1)


def audit_case(exp, model, graph, disease, compound, score, evidence, matches):
    kg = exp.kg
    drug = int(exp.c_nodes[compound])
    ordered = sorted(evidence, key=lambda gene: (min(len(path) for _, path in evidence[gene]), gene))
    original = rank_interval(score, compound)
    rows = []

    def measure(test, arm, genes, path_genes):
        updated = kg.prepare(test, exp.device, graph)
        scores = exp.rank(model, updated, [disease])[0]
        interval = rank_interval(scores, compound)
        rows.append({'test': arm, 'genes': '|'.join(kg.ids[g] for g in genes),
                     'logit_drop': float(score[compound] - scores[compound]),
                     'rank_min': interval[0], 'rank_max': interval[1],
                     'rank_shift': (sum(interval) - sum(original)) / 2,
                     'top20_loss': top20_fraction(original) - top20_fraction(interval),
                     'remaining_path_targets': path_genes})
        return scores

    repeated = {}
    for test, genes in [('single', ordered[:1]), ('all', ordered)]:
        if test not in matches:
            continue
        frozen = tuple(genes)
        if frozen in repeated:
            continue
        repeated[frozen] = test
        removed = remove_targets(graph.edges, drug, genes)
        remaining = len(evidence.keys() - set(genes))
        measure(removed, f'{test}_target', genes, remaining)
        if test == 'all' and remaining:
            raise AssertionError('Some indexed paths survived the complete first-edge cut')
        for control in matches[test]:
            change = remove_targets(graph.edges, drug, control)
            measure(change, f'{test}_control', control, len(evidence))
        original_bindings = graph.edges['CbG']
        deleted = original_bindings[(original_bindings[:, 0] == drug) & np.isin(original_bindings[:, 1], genes)]
        if len(genes) > 1:
            partial = deleted[deleted[:, 1] == ordered[0]]
            measure(with_additions(removed, {'CbG': partial}), f'{test}_restore_one', [ordered[0]], remaining + 1)
        restored = measure(with_additions(removed, {'CbG': deleted}), f'{test}_restore_all', genes, len(evidence))
        if not np.allclose(score, restored, rtol=1e-4, atol=2e-5):
            raise ValueError('Restored graph scores did not match the original')
    return rows, original


def local_audit(exp, graph, fits):
    kg = exp.kg
    index = PathIndex(graph.edges)
    degree = sum(np.bincount(pairs.ravel(), minlength=len(kg.ids)) for pairs in graph.edges.values())
    binding = np.bincount(graph.edges['CbG'][:, 1], minlength=len(kg.ids))
    bins = np.floor(np.log2(1 + np.column_stack((binding, degree)))).astype(int)
    splits = {split['fold']: split for split in exp.splits}
    cases, rows, coverage = [], [], []
    for (fold, seed), (record, saved, checkpoint) in fits.items():
        rng = np.random.default_rng(20261119 + 403 * fold + 7919 * seed)
        if digest(checkpoint) != record['checkpoint_sha256']:
            raise ValueError(f'Invalid saved checkpoint: {checkpoint.name}')
        model = exp.new_ranker('fusion')
        model.load_state_dict(torch.load(checkpoint, map_location=exp.device, weights_only=True))
        split = splits[fold]
        diseases = exp.data.disease_indices(split['test'])
        seen = exp.data.labels[exp.data.disease_indices(split['train'])].sum(axis=0) > 0
        scores = exp.rank(model, graph, diseases)
        if not np.allclose(scores, saved['test'], rtol=1e-4, atol=2e-5):
            raise ValueError(f'Checkpoint prediction did not reproduce for fold {fold}, seed {seed}')
        order = np.argsort(-scores, axis=1, kind='stable')
        strata = [(lo, hi, bool(history)) for lo, hi in RANK_BANDS for history in (0, 1)]
        for group, (lo, hi, history) in enumerate(strata):
            quota = (exp.args.cases_per_fold + len(strata) - group - 1) // len(strata)
            if not quota:
                continue
            slots = [(i, int(j)) for i, ranks in enumerate(order[:, lo - 1:hi]) for j in ranks
                     if bool(seen[j]) == history]
            counts = Counter(candidates=len(slots))
            for candidate in rng.permutation(len(slots)):
                i, compound = slots[int(candidate)]
                disease = int(diseases[i])
                drug, condition = int(exp.c_nodes[compound]), int(exp.d_nodes[disease])
                counts['checked'] += 1
                evidence = index.extract(drug, condition)
                if not evidence:
                    counts['without_paths'] += 1
                    continue
                alternatives = index.targets[drug] - evidence.keys()
                ordered = sorted(evidence, key=lambda gene: (min(len(path) for _, path in evidence[gene]), gene))
                matches = {}
                for arm, targets in [('single', ordered[:1]), ('all', ordered)]:
                    controls = matched_controls(targets, alternatives, bins, rng, exp.args.controls_per_case)
                    if controls:
                        matches[arm] = controls
                if not matches:
                    counts['no_control'] += 1
                    continue
                tests, rank = audit_case(exp, model, graph, disease, compound, scores[i], evidence, matches)
                case_id = f'f{fold}_s{seed}_{disease}_{compound}'
                rows.extend(dict(row, case=case_id, fold=fold, seed=seed, disease=kg.ids[condition],
                                 compound=kg.ids[drug]) for row in tests)
                cases.append({'case': case_id, 'original_rank': rank, 'rank_band': [lo, hi],
                              'seen_training_drug': history, 'heldout_known': bool(exp.data.labels[disease, compound]),
                              'disease': kg.ids[condition], 'compound': kg.ids[drug],
                              'paths': [{'type': name, 'nodes': [kg.ids[node] for node in path]}
                                        for paths in evidence.values() for name, path in paths],
                              'control_counts': {k: len(v) for k, v in matches.items()}})
                counts['matched'] += 1
                if counts['matched'] == quota:
                    break
            coverage.append({'fold': fold, 'seed': seed, 'rank_band': [lo, hi], 'seen_training_drug': history,
                             'quota': quota, **counts})
    write_json(exp.out / 'local_cases.json', {'cases': cases, 'coverage': coverage, 'selection_uses_labels': False})
    columns = ['case', 'fold', 'seed', 'disease', 'compound', 'test', 'genes', 'logit_drop',
               'rank_min', 'rank_max', 'rank_shift', 'top20_loss', 'remaining_path_targets']
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(exp.out / 'local_interventions.csv', index=False)
    fields = ['logit_drop', 'rank_shift', 'top20_loss']
    pairs = []
    for test in ('single', 'all'):
        target = frame[frame.test == f'{test}_target'].set_index(['disease', 'case'])[fields]
        controls = frame[frame.test == f'{test}_control'].groupby(['disease', 'case'])
        if target.empty:
            continue
        delta = target - controls[fields].mean()
        pairs.append(delta.assign(test=test, controls=controls.size()).reset_index())
    if pairs:
        paired = pd.concat(pairs, ignore_index=True)
        paired.to_csv(exp.out / 'local_paired_deltas.csv', index=False)
        paired.groupby(['test', 'disease'])[fields].mean().groupby('test').agg(['mean', 'size']).to_csv(
            exp.out / 'local_summary.csv')
