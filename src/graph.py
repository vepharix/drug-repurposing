"""Hetionet graph variants used in all three stages."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

CORE = ('CbG', 'DaG', 'GiG')
GROUPS = {
    'target': ('CbG',),
    'disease_gene': ('DaG',),
    'pathway': ('GpPW',),
    'expression': ('CuG', 'CdG', 'DuG', 'DdG'),
    'tissue': ('AeG', 'DlA', 'AdG', 'AuG'),
}
EXCLUDED = frozenset(('CtD', 'CpD'))
PROXIES = frozenset(('DrD', 'CrC', 'PCiC', 'CcSE', 'DpS'))


class Hetionet:
    def __init__(self, root: Path):
        raw = root / 'data/hetionet'
        nodes = pd.read_csv(raw / 'hetionet-v1.0-nodes.tsv', sep='\t')
        edges = pd.read_csv(raw / 'hetionet-v1.0-edges.sif.gz', sep='\t')
        self.ids = nodes.id.tolist()
        self.names = nodes.name.tolist()
        self.types = nodes.kind.to_numpy()
        self.lookup = {key: i for i, key in enumerate(self.ids)}
        self.node_type = pd.get_dummies(nodes.kind, dtype=np.float32).to_numpy()
        self.counts = {key: int(count) for key, count in edges.metaedge.value_counts().items()}
        self.edges = {}
        self.signatures = {}
        self.symmetric = set()
        if not EXCLUDED <= self.counts.keys() or len(self.lookup) != len(nodes):
            raise ValueError('Unexpected node or clinical relation schema')
        for rel, table in edges.groupby('metaedge', sort=True):
            if rel in EXCLUDED:
                continue
            source = table.source.map(self.lookup).to_numpy(dtype=np.int32)
            target = table.target.map(self.lookup).to_numpy(dtype=np.int32)
            kinds = (self.types[source[0]], self.types[target[0]])
            if not ((self.types[source] == kinds[0]).all() and (self.types[target] == kinds[1]).all()):
                raise ValueError(f'Unexpected endpoint types: {rel}')
            self.signatures[rel] = kinds
            pairs = np.stack((source, target), axis=1)
            if rel in ('GiG', 'GcG', 'CrC', 'DrD'):
                self.symmetric.add(rel)
                pairs = np.sort(pairs, axis=1)
            pairs = np.unique(pairs, axis=0)
            self.edges[rel] = pairs
        self.channels = tuple((r, reverse) for r in self.edges for reverse in
                              ((False,) if r in self.symmetric else (False, True)))

    def subset(self, relations):
        return {r: self.edges[r] for r in relations}

    def prepare(self, edges, device, previous=None):
        if not set(edges) <= set(self.edges):
            raise ValueError('Graph contains unapproved relation types')
        n = len(self.ids)
        features = [self.node_type]
        matrices = {}
        for k, (rel, reverse) in enumerate(self.channels):
            pairs = edges.get(rel)
            if pairs is None or not len(pairs):
                features.append(np.zeros((n, 1), dtype=np.float32))
                continue
            if previous is not None and pairs is previous.edges.get(rel):
                matrices[k] = previous.matrices[k]
                features.append(previous.degree_columns[k])
                continue
            src, dst = pairs.T
            if rel in self.symmetric:
                src, dst = np.r_[src, dst], np.r_[dst, src]
            if reverse:
                src, dst = dst, src
            degree = np.bincount(dst, minlength=n)
            normalizer = np.reciprocal(np.maximum(degree[dst], 1).astype(np.float32))
            csr = sparse.csr_matrix((normalizer, (dst, src)), shape=(n, n))
            matrices[k] = torch.sparse_csr_tensor(torch.from_numpy(csr.indptr),
                torch.from_numpy(csr.indices), torch.from_numpy(csr.data), size=csr.shape, device=device)
            features.append((np.log1p(degree).astype(np.float32) / 5).reshape(-1, 1))
        return PreparedGraph(edges, matrices, features[1:], torch.from_numpy(np.concatenate(features, axis=1)).to(device))


class PreparedGraph:
    def __init__(self, edges, matrices, degree_columns, features):
        self.edges = edges
        self.matrices = matrices
        self.degree_columns = degree_columns
        self.features = features


def with_additions(base, additions):
    result = dict(base)
    for rel, pairs in additions.items():
        result[rel] = np.concatenate((result[rel], pairs)) if rel in result else pairs
    return result


def budget_design(data, seed, fractions):
    """Preserve a shared core, reserve a deterministic disjoint pool and nest budgets."""
    rng = np.random.default_rng(seed)
    base = data.subset(CORE)
    pools = {}
    for group, relations in GROUPS.items():
        for rel in relations:
            items = data.edges[rel][rng.permutation(len(data.edges[rel]))]
            if rel in CORE:
                boundary = 3 * len(items) // 4
                base[rel], items = items[:boundary], items[boundary:]
            pools[group, rel] = items
    def combine(relations):
        return {rel: pairs for (_, rel), pairs in relations.items()}
    capacity = min(sum(len(p) for (g, _), p in pools.items() if g == group) for group in GROUPS)
    budgets = sorted({round(capacity * f) for f in fractions})
    if not budgets or budgets[0] < 1 or budgets[-1] > capacity:
        raise ValueError('Budgets exceed the common reserve capacity')
    all_pools = combine(pools)
    degree = np.bincount(np.concatenate([p.ravel() for p in base.values()]), minlength=len(data.ids))

    def ranking(pool, high_degree=False):
        rels = np.concatenate([np.repeat(rel, len(arr)) for rel, arr in pool.items()])
        pairs = np.concatenate(list(pool.values()))
        order = rng.permutation(len(pairs))
        if high_degree:
            strength = degree[pairs[order]].sum(axis=1)
            order = order[np.argsort(-strength, kind='stable')]
        fill = {}
        for n in budgets:
            chosen = order[:n]
            fill[n] = with_additions(base, {rel: pairs[chosen[rels[chosen] == rel]]
                for rel in np.unique(rels[chosen])})
        return fill

    arms = {f'{group}:{n}': graph for group in GROUPS for n, graph in
            ranking({r: pools[group, r] for r in GROUPS[group]}).items()}
    arms.update({f'random:{n}': graph for n, graph in ranking(all_pools).items()})
    arms.update({f'degree:{n}': graph for n, graph in ranking(all_pools, True).items()})
    return base, arms, budgets


def rewire_bipartite(pairs, seed, background=None):
    """Swap endpoints in a typed bipartite relation, preserving both degrees."""
    rng = np.random.default_rng(seed)
    result = pairs.copy()
    observed = set(map(tuple, result))
    forbidden = set() if background is None else set(map(tuple, background))
    if observed & forbidden:
        raise ValueError('The reserved edges overlap the budget background')
    swaps = 0
    for i, j in rng.integers(len(result), size=(len(result) * 8, 2)):
        a, b = result[i]
        c, d = result[j]
        if (a == c or b == d or (a, d) in observed or (c, b) in observed
                or (a, d) in forbidden or (c, b) in forbidden):
            continue
        observed.remove((a, b))
        observed.remove((c, d))
        observed.update(((a, d), (c, b)))
        result[i, 1], result[j, 1] = d, b
        swaps += 1
    audit = {'swaps': swaps, 'edges': len(result), 'retained_fraction': sum(tuple(p) in observed for p in pairs) / len(pairs)}
    if any(not np.array_equal(np.bincount(pairs[:, i]), np.bincount(result[:, i])) for i in range(2)):
        raise AssertionError('Rewire failed degree preservation')
    return result, audit


def neighbors(pairs):
    table = defaultdict(set)
    for a, b in pairs:
        table[int(a)].add(int(b))
    return table
