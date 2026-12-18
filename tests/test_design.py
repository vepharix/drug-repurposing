"""Small, CPU-only checks for the scientific comparison contracts."""
from types import SimpleNamespace

import numpy as np

from src.graph import CORE, GROUPS, budget_design, rewire_bipartite
from experiments.evidence_study.interventions import PathIndex, matched_sets, rank_interval, remove_targets
from experiments.evidence_study.confirm_local import audit_case, matched_controls


def test_equal_budgets_are_nested_and_use_disjoint_reserves():
    relations = sorted(set(CORE).union(*GROUPS.values()))
    edges = {r: np.stack((np.arange(20), np.arange(20, 40)), axis=1) for r in relations}
    data = SimpleNamespace(edges=edges, ids=list(range(40)), subset=lambda keys: {k: edges[k] for k in keys})
    base, arms, budgets = budget_design(data, 29, [.4, 1.])
    original = {(r, *p) for r, pairs in base.items() for p in pairs}
    assert budgets == [2, 5]
    for group in (*GROUPS.keys(), 'random', 'degree'):
        smaller = original
        for budget in budgets:
            actual = {(r, *p) for r, pairs in arms[f'{group}:{budget}'].items() for p in pairs}
            assert smaller <= actual
            assert len(actual - original) == budget
            smaller = actual


def test_matched_rewire_retains_degrees_and_avoids_background_duplicates():
    candidates = np.array([[0, 4], [1, 5], [2, 6], [3, 7]])
    background = np.array([[0, 7], [1, 6]])
    result, audit = rewire_bipartite(candidates, seed=32, background=background)
    assert audit['swaps'] > 0
    assert not (set(map(tuple, result)) & set(map(tuple, background)))
    for col in range(2):
        np.testing.assert_array_equal(np.sort(result[:, col]), np.sort(candidates[:, col]))


def test_intervention_identifies_paths_and_only_removes_selected_bindings():
    edges = {'CbG': np.array([[0, 1], [0, 2], [0, 3], [7, 1]]),
             'DaG': np.array([[4, 1], [4, 5]]), 'GiG': np.array([[2, 5]]),
             'GpPW': np.array([[1, 6], [5, 6]])}
    got = PathIndex(edges).extract(0, 4)
    assert set(got) == {1, 2}
    assert {label for label, _ in got[1]} == {'shared_gene', 'shared_pathway'}
    assert matched_sets([1], [3], np.zeros((8, 2), dtype=int), np.random.default_rng(1), 3) == [(3,)]
    np.testing.assert_array_equal(remove_targets(edges, 0, [1])['CbG'], [[0, 2], [0, 3], [7, 1]])
    assert rank_interval(np.array([1., 2., 1.]), 0) == (2, 3)


def test_full_path_cut_dose_and_restoration():
    edges = {'CbG': np.array([[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]])}
    graph = SimpleNamespace(edges=edges)
    kg = SimpleNamespace(ids=list(map(str, range(6))), prepare=lambda edges, *_: edges)

    def lookup(_model, changed, _diseases):
        supported = np.isin(changed['CbG'][:, 1], [1, 2]).sum()
        return np.array([[float(supported), .5]])

    exp = SimpleNamespace(kg=kg, c_nodes=[0], device='cpu', rank=lookup)
    evidence = {1: [('shared_gene', (0, 1, 6))], 2: [('shared_gene', (0, 2, 6))]}
    rng = np.random.default_rng(2)
    controls = matched_controls([1, 2], [3, 4, 5], np.zeros((6, 2)), rng, 3)
    assert len(controls) == 3
    rows, rank = audit_case(exp, None, graph, 0, 0, np.array([2., .5]), evidence,
                           {'single': [(3,)], 'all': controls})
    by_test = {r['test']: r for r in rows}
    assert rank == (1, 1)
    assert by_test['all_target']['remaining_path_targets'] == 0
    assert by_test['all_target']['rank_shift'] == 1
    assert by_test['all_control']['logit_drop'] == 0
    assert by_test['all_restore_one']['logit_drop'] == 1
    assert by_test['all_restore_all']['logit_drop'] == 0
