"""Held-out edge interventions and matched, same-compound control deletions."""
from collections import defaultdict
from itertools import islice

import numpy as np
import pandas as pd
import torch

from src.evaluation import digest, write_json
from src.graph import neighbors


class PathIndex:
    def __init__(self, edges):
        self.targets = neighbors(edges['CbG'])
        self.associations = neighbors(edges['DaG'])
        self.pathways = neighbors(edges['GpPW'])
        self.interactions = neighbors(edges['GiG'])
        for a, b in edges['GiG']:
            self.interactions[int(b)].add(int(a))

    def extract(self, drug, disease):
        disease_genes = self.associations[disease]
        disease_pathways = defaultdict(set)
        for gene in disease_genes:
            for pathway in self.pathways[gene]:
                disease_pathways[pathway].add(gene)
        found = {}
        for target in sorted(self.targets[drug]):
            paths = []
            if target in disease_genes:
                paths.append(('shared_gene', (drug, target, disease)))
            paths += [('gene_interaction', (drug, target, gene, disease))
                      for gene in islice(sorted(self.interactions[target] & disease_genes), 2)]
            pathways = sorted(self.pathways[target] & disease_pathways.keys())
            for pathway in islice(pathways, 2):
                gene = min(disease_pathways[pathway])
                paths.append(('shared_pathway', (drug, target, pathway, gene, disease)))
            if paths:
                found[target] = paths
        return found


def rank_interval(scores, candidate):
    score = scores[candidate]
    return int(1 + (scores > score).sum()), int((scores >= score).sum())


def matched_sets(targets, alternatives, degrees, rng, repetitions):
    """Match CbG gene degree and total incident degree in log2 bins."""
    controls = []
    targets = tuple(sorted(targets))
    for _ in range(repetitions * 12):
        available = set(alternatives)
        selected = []
        for target in targets:
            pool = sorted(g for g in available if np.abs(degrees[g] - degrees[target]).max() <= 1)
            if not pool:
                break
            distance = np.abs(degrees[pool] - degrees[target]).sum(axis=1)
            gene = int(rng.choice(np.asarray(pool)[distance == distance.min()]))
            selected.append(gene)
            available.remove(gene)
        if len(selected) == len(targets):
            match = tuple(sorted(selected))
            if match not in controls:
                controls.append(match)
            if len(controls) == repetitions:
                break
    return controls


def remove_targets(edges, compound, targets):
    updated = dict(edges)
    pairs = edges['CbG']
    removed = (pairs[:, 0] == compound) & np.isin(pairs[:, 1], targets)
    if removed.sum() != len(targets):
        raise ValueError('An intervention requested a missing CbG edge')
    updated['CbG'] = pairs[~removed]
    return updated


def intervene(exp, graph, fits):
    kg = exp.kg
    paths = PathIndex(graph.edges)
    degree = np.zeros(len(kg.ids), dtype=np.int64)
    for pairs in graph.edges.values():
        degree += np.bincount(pairs.ravel(), minlength=len(kg.ids))
    binding = np.bincount(graph.edges['CbG'][:, 1], minlength=len(kg.ids))
    bins = np.floor(np.log2(1 + np.column_stack((binding, degree)))).astype(int)
    splits = {s['fold']: s for s in exp.splits}
    cases, skipped, rows = [], [], []
    for (fold, seed), (record, saved, checkpoint) in fits.items():
        rng = np.random.default_rng(exp.args.budget_seed + 403 * fold + 7919 * seed)
        if digest(checkpoint) != record['checkpoint_sha256']:
            raise ValueError(f'Invalid saved checkpoint: {checkpoint.name}')
        model = exp.new_ranker('fusion')
        model.load_state_dict(torch.load(checkpoint, map_location=exp.device, weights_only=True))
        diseases = exp.data.disease_indices(splits[fold]['test'])
        reranked = exp.rank(model, graph, diseases)
        if not np.allclose(reranked, saved['test'], rtol=1e-4, atol=2e-5):
            raise ValueError(f'Checkpoint prediction did not reproduce for fold {fold}, seed {seed}')
        accepted = 0
        for i in rng.permutation(len(diseases)):
            if accepted == exp.args.cases_per_fold:
                break
            disease = int(diseases[i])
            disease_node = int(exp.d_nodes[disease])
            best = np.argsort(-reranked[i], kind='stable')[:20]
            for compound in best:
                compound = int(compound)
                compound_node = int(exp.c_nodes[compound])
                evidence = paths.extract(compound_node, disease_node)
                if not evidence:
                    continue
                # Intervene on up to two CbG edges. Prefer shorter paths, then node ID.
                ordered = sorted(evidence, key=lambda g: (min(len(p) for _, p in evidence[g]), g))
                alternatives = paths.targets[compound_node] - evidence.keys()
                targets = ordered[:2]
                controls = matched_sets(targets, alternatives, bins, rng, exp.args.controls_per_case)
                if not controls and len(targets) == 2:
                    for target in ordered:
                        targets = [target]
                        controls = matched_sets(targets, alternatives, bins, rng, exp.args.controls_per_case)
                        if controls:
                            break
                if not controls:
                    continue
                base = reranked[i]
                base_rank = rank_interval(base, compound)
                case_id = f'f{fold}_s{seed}_{disease}_{compound}'
                ids = kg.ids
                cases.append({'case': case_id, 'fold': fold, 'seed': seed,
                    'disease': ids[disease_node], 'compound': ids[compound_node],
                    'disease_name': kg.names[disease_node], 'compound_name': kg.names[compound_node],
                    'heldout_known': bool(exp.data.labels[disease, compound]), 'original_rank': base_rank,
                    'graph': 'expanded', 'paths': [{'type': kind, 'nodes': [ids[n] for n in path],
                        'names': [kg.names[n] for n in path]} for gene in targets for kind, path in evidence[gene]],
                    'target_genes': [ids[g] for g in targets], 'controls': [[ids[g] for g in c] for c in controls],
                    'degree_bins': {ids[g]: bins[g].tolist() for g in set(targets).union(*controls)}})
                for arm, genes in [('targeted', targets)] + [('matched_control', c) for c in controls]:
                    changed = kg.prepare(remove_targets(graph.edges, compound_node, genes), exp.device, graph)
                    new = exp.rank(model, changed, [disease])[0]
                    lo, hi = rank_interval(new, compound)
                    rows.append({'case': case_id, 'fold': fold, 'seed': seed, 'arm': arm,
                        'removed_edges': len(genes), 'genes': '|'.join(ids[g] for g in genes),
                        'original_logit': float(base[compound]), 'intervened_logit': float(new[compound]),
                        'logit_drop': float(base[compound] - new[compound]), 'original_rank_min': base_rank[0],
                        'original_rank_max': base_rank[1], 'rank_min': lo, 'rank_max': hi,
                        'rank_change_midpoint': (lo + hi - sum(base_rank)) / 2})
                accepted += 1
                break
            else:
                skipped.append({'fold': fold, 'seed': seed, 'disease': exp.data.diseases[disease],
                                'reason': 'No top-20 case with both recorded paths and matched nonpath CbG controls'})
    columns = ['case','fold','seed','arm','removed_edges','genes','original_logit','intervened_logit','logit_drop',
               'original_rank_min','original_rank_max','rank_min','rank_max','rank_change_midpoint']
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(exp.out / 'case_interventions.csv', index=False)
    values = ['logit_drop', 'rank_change_midpoint']
    lift = pd.DataFrame(columns=values)
    if not frame.empty:
        by_arm = frame.groupby(['case', 'arm'])[values].mean()
        lift = by_arm.xs('targeted', level='arm') - by_arm.xs('matched_control', level='arm')
    lift.rename_axis('case').to_csv(exp.out / 'case_paired_deltas.csv')
    write_json(exp.out / 'case_paths.json', {'cases': cases, 'skipped_diseases': skipped,
        'case_count': len(cases), 'median_paired_deltas': lift.median().to_dict() if not lift.empty else {},
        'selection_uses_known_labels': False, 'matched_control_count': int((frame.arm == 'matched_control').sum())})
