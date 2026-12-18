"""Run the expanded-graph, evidence-budget, and intervention experiments."""
import argparse
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn

from src.data import DATA, REFERENCE_SPLITS, ROOT, Data
from src.evaluation import digest, expected_topk, fingerprint, per_disease_metrics, seed_all, write_json
from src.baselines import transfer_scores
from src.graph import CORE, GROUPS, PROXIES, EXCLUDED, Hetionet, budget_design, rewire_bipartite, with_additions
from src.model import Ranker

HERE = Path(__file__).resolve().parent


def load_names(data, device):
    folder = DATA / 'embeddings'
    vectors = np.load(folder / 'biolinkbert_candidate_embeddings.npy')
    order = json.loads((folder / 'entity_id_to_embedding_index.json').read_text(encoding='utf-8'))
    return tuple(torch.as_tensor(vectors[[order[x] for x in ids]], dtype=torch.float32, device=device)
                 for ids in (data.compounds, data.diseases))


class Experiment:
    def __init__(self, args):
        self.args = args
        self.out = args.output.resolve()
        self.device = torch.device(args.device)
        self.data = Data()
        self.kg = Hetionet(ROOT)
        split_path = REFERENCE_SPLITS
        self.splits = json.loads(split_path.read_text(encoding='utf-8'))
        if not isinstance(self.splits, list):
            raise ValueError('Expected the saved list of reference folds')
        self.splits = [s for s in self.splits if s['fold'] in args.folds]
        if len(self.splits) != len(set(args.folds)) or not self.splits:
            raise ValueError('Select one or more of the five saved folds')
        for split in self.splits:
            partitions = [set(split[k]) for k in ('train', 'val', 'test')]
            if sum(map(len, partitions)) != len(self.data.diseases) or set.union(*partitions) != set(self.data.diseases):
                raise ValueError('The saved fold is not disease disjoint or does not cover the evaluation set')
        self.names = load_names(self.data, self.device)
        self.c_nodes, self.d_nodes = [torch.tensor([self.kg.lookup[x] for x in ids], device=self.device)
                                      for ids in (self.data.compounds, self.data.diseases)]
        self.c_index = torch.arange(len(self.data.compounds), device=self.device)
        self.records = []
        spec = {k: v for k, v in vars(args).items() if k not in ('output', 'stages')}
        inputs = [split_path]
        inputs += sorted((DATA / 'hetionet').glob('hetionet-v1.0-*'))
        inputs += sorted((DATA / 'labels').glob('*.tsv'))
        inputs += [DATA / 'embeddings' / name for name in
                   ('biolinkbert_candidate_embeddings.npy', 'entity_id_to_embedding_index.json')]
        inputs += sorted((ROOT / 'src').glob('*.py')) + sorted(HERE.glob('*.py'))
        manifest = {'settings': spec, 'inputs': {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                    'compounds': self.data.compounds, 'evaluation_diseases': self.data.diseases,
                    'torch': str(torch.__version__)}
        self.signature = fingerprint(manifest)
        path = self.out / 'manifest.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))['signature'] != self.signature:
            raise ValueError('The output belongs to a different run. Use a new directory.')
        write_json(path, dict(manifest, signature=self.signature))
        write_json(self.out / 'graph_audit.json', {'nodes': len(self.kg.ids), 'source_counts': self.kg.counts,
            'message_passing_counts': {k: len(v) for k, v in self.kg.edges.items()},
            'excluded_labels': sorted(EXCLUDED), 'proxy_sensitivity_excludes': sorted(PROXIES),
            'channels': list(self.kg.channels)})

    def new_ranker(self, kind):
        return Ranker(kind, self.kg.node_type.shape[1] + len(self.kg.channels), self.names[0].shape[1],
                      len(self.kg.channels), width=self.args.width).to(self.device)

    def rank(self, model, graph, rows):
        model.eval()
        with torch.no_grad():
            encoded = model.encode(graph, self.names, self.c_nodes, self.d_nodes)
            return np.stack([model.score(encoded, self.c_index, torch.full_like(self.c_index, int(d))).cpu().numpy()
                             for d in rows])

    def train(self, model, graph, split):
        c, d, labels = self.data.training(split)
        c, d, labels = [torch.as_tensor(x, device=self.device) for x in (c, d, labels)]
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        val = self.data.disease_indices(split['val'])
        best, state, chosen, stale = -1., None, 0, 0
        self.validation_history = []
        for epoch in range(1, self.args.epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            encoded = model.encode(graph, self.names, self.c_nodes, self.d_nodes)
            loss = nn.functional.binary_cross_entropy_with_logits(model.score(encoded, c, d), labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            if epoch % 2 and epoch != self.args.epochs:
                continue
            scores = self.rank(model, graph, val)
            ap = float(per_disease_metrics(self.data.labels[val], scores)['ap'].mean())
            self.validation_history.append({'epoch': epoch, 'loss': float(loss.detach()), 'macro_ap': ap})
            if ap > best + 1e-9:
                best, chosen, stale = ap, epoch, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if epoch >= 16 and stale >= self.args.patience:
                break
        model.load_state_dict(state)
        return chosen

    def fit_arm(self, name, kind, graph):
        records = {}
        for split in self.splits:
            deterministic = kind in ('popularity', 'gene_transfer')
            seeds = self.args.seeds[:1] if deterministic else self.args.seeds
            for seed in seeds:
                fold = split['fold']
                key = f"{name.replace(':', '_')}__{kind}__f{fold}__s{seed}"
                arrays = self.out / 'scores' / f'{key}.npz'
                checkpoint = self.out / 'checkpoints' / f'{key}.pt'
                record_path = self.out / 'records' / f'{key}.json'
                val, test, train = [self.data.disease_indices(split[k]) for k in ('val', 'test', 'train')]
                if record_path.exists() and arrays.exists() and (checkpoint.exists() or deterministic):
                    rec = json.loads(record_path.read_text(encoding='utf-8'))
                    with np.load(arrays) as saved:
                        vs, ts = saved['val'], saved['test']
                else:
                    start = time.monotonic()
                    epoch = None
                    self.validation_history = []
                    if kind == 'popularity':
                        pop = self.data.labels[train].sum(axis=0)
                        vs, ts = np.tile(pop, (len(val), 1)), np.tile(pop, (len(test), 1))
                    elif kind == 'gene_transfer':
                        pairs = self.kg.edges['DaG']
                        n = len(self.kg.ids)
                        profiles = sparse.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
                        profiles = profiles[self.d_nodes.cpu().numpy()]
                        scores = transfer_scores(profiles, self.data.labels, train, specificity=True)
                        vs, ts = scores[val], scores[test]
                    else:
                        seed_all(seed)
                        model = self.new_ranker(kind)
                        epoch = self.train(model, graph, split)
                        vs, ts = self.rank(model, graph, val), self.rank(model, graph, test)
                        checkpoint.parent.mkdir(exist_ok=True)
                        interim = checkpoint.with_suffix('.tmp')
                        torch.save(model.state_dict(), interim)
                        interim.replace(checkpoint)
                    arrays.parent.mkdir(exist_ok=True)
                    interim = arrays.with_suffix('.tmp')
                    with interim.open('wb') as file:
                        np.savez_compressed(file, val=vs, test=ts)
                    interim.replace(arrays)
                    rec = {'arm': name, 'model': kind, 'fold': fold, 'seed': seed,
                           'selected_epoch': epoch, 'seconds': round(time.monotonic() - start, 3),
                           'edges': {r: len(e) for r,e in graph.edges.items()} if graph else {},
                           'signature': self.signature, 'scores_sha256': digest(arrays),
                           'checkpoint_sha256': digest(checkpoint) if checkpoint.exists() else None}
                    if self.validation_history:
                        rec['validation_history'] = self.validation_history
                    write_json(record_path, rec)
                if (rec['signature'] != self.signature or digest(arrays) != rec['scores_sha256']
                        or (not deterministic and digest(checkpoint) != rec['checkpoint_sha256'])):
                    raise ValueError(f'Invalid saved results: {key}')
                scores = {'val': vs, 'test': ts}
                zero_training = self.data.labels[train].sum(axis=0) == 0
                for partition, indices in [('val', val), ('test', test)]:
                    metrics = per_disease_metrics(self.data.labels[indices], scores[partition])
                    for i, d in enumerate(indices):
                        row = {'arm': name, 'model': kind, 'fold': fold, 'seed': seed,
                               'partition': partition, 'disease': self.data.diseases[d]}
                        row.update({mn: float(m[i]) for mn, m in metrics.items()})
                        if partition == 'test':
                            known = self.data.labels[d].astype(bool)
                            for label, group in [('zero_training_drug', zero_training), ('seen_training_drug', ~zero_training)]:
                                y = known & group
                                row[f'{label}_positives'] = int(y.sum())
                                row[f'{label}_recall_at_20'] = expected_topk(y, ts[i], 20)[0] if y.any() else None
                        self.records.append(row)
                records[fold, seed] = (rec, scores, checkpoint)
                print(f'{name:23} {kind:13} fold={fold} seed={seed} best={rec["selected_epoch"]} seconds={rec["seconds"]}', flush=True)
        return records

    def results(self):
        return pd.DataFrame(self.records)


def stage_one(exp):
    core = exp.kg.prepare(exp.kg.subset(CORE), exp.device)
    expanded = exp.kg.prepare(exp.kg.edges, exp.device, core)
    for kind in ('popularity', 'gene_transfer', 'text'):
        exp.fit_arm('reference', kind, None)
    for kind in ('graph', 'fusion'):
        exp.fit_arm('core', kind, core)
        exp.fit_arm('expanded', kind, expanded)
    strict = exp.kg.prepare({r: pairs for r, pairs in exp.kg.edges.items() if r not in PROXIES}, exp.device, expanded)
    exp.fit_arm('proxy_restricted', 'fusion', strict)


def stage_two(exp):
    base, variants, budgets = budget_design(exp.kg, exp.args.budget_seed, exp.args.budget_fractions)
    prepared = exp.kg.prepare(base, exp.device)
    exp.fit_arm('budget_base', 'fusion', prepared)
    write_json(exp.out / 'budget_design.json', {'seed': exp.args.budget_seed, 'absolute_budgets': budgets,
        'base_edges': {r: len(a) for r, a in base.items()}, 'groups': GROUPS, 'arms': {
            name: {r: len(a) for r,a in arm.items()} for name, arm in variants.items()}})
    for name, arm in variants.items():
        exp.fit_arm(name, 'fusion', exp.kg.prepare(arm, exp.device, prepared))
    # Rewire only the largest reserved additions while leaving the common background intact.
    controls = {}
    for group, relations in GROUPS.items():
        original = variants[f'{group}:{budgets[-1]}']
        additions = {}
        counts = {}
        for i, rel in enumerate(relations):
            background = base.get(rel)
            start = 0 if background is None else len(background)
            if rel not in original or len(original[rel]) == start:
                continue
            additions[rel], counts[rel] = rewire_bipartite(original[rel][start:], exp.args.budget_seed + 106 + i, background)
        name = f'{group}_rewired:{budgets[-1]}'
        exp.fit_arm(name, 'fusion', exp.kg.prepare(with_additions(base, additions), exp.device, prepared))
        controls[name] = counts
    write_json(exp.out / 'budget_rewiring.json', controls)
    data = exp.results()
    decision = []
    outcomes = []
    for budget in budgets:
        names = [f'{group}:{budget}' for group in GROUPS]
        relevant = data[data.arm.isin(names)]
        for (fold, seed), part in relevant.groupby(['fold','seed']):
            validation = part[part.partition == 'val'].groupby('arm').ap.mean().sort_index()
            chosen = validation.idxmax()
            decision.append({'budget': budget, 'fold': int(fold), 'seed': int(seed), 'arm': chosen,
                             'validation_macro_ap': float(validation[chosen]), 'validation_options': validation.to_dict()})
            selected = part[(part.partition == 'test') & (part.arm == chosen)].copy()
            selected['arm'] = f'validation_policy:{budget}'
            outcomes += selected.to_dict(orient='records')
    exp.records.extend(outcomes)
    write_json(exp.out / 'budget_selection.json', decision)
    expanded = exp.kg.prepare(exp.kg.edges, exp.device)
    exp.fit_arm('expanded', 'fusion', expanded)
    for group, relations in GROUPS.items():
        arm = {r: pairs for r, pairs in exp.kg.edges.items() if r not in relations}
        exp.fit_arm(f'without_{group}', 'fusion', exp.kg.prepare(arm, exp.device, expanded))


def stage_three(exp):
    from .interventions import intervene
    expanded = exp.kg.prepare(exp.kg.edges, exp.device)
    fitted = exp.fit_arm('expanded', 'fusion', expanded)
    wiring = dict(exp.kg.edges)
    audit = {}
    for i, rel in enumerate(('CbG', 'DaG', 'GpPW')):
        wiring[rel], audit[rel] = rewire_bipartite(wiring[rel], exp.args.budget_seed + i)
    write_json(exp.out / 'rewiring.json', audit)
    exp.fit_arm('matched_rewire', 'fusion', exp.kg.prepare(wiring, exp.device, expanded))
    intervene(exp, expanded, fitted)


def summarize(frame, dest, seed):
    test = frame[frame.partition == 'test']
    metrics = [c for c in test if c.startswith(('ap', 'recall_', 'disease_hit_')) or c.endswith('_recall_at_20')]
    # Give each disease equal weight after averaging over initialization.
    per_disease = test.groupby(['arm', 'model', 'disease'])[metrics].mean()
    grouped = per_disease.groupby(['arm', 'model'])
    means = grouped.mean()
    means.insert(0, 'diseases', grouped.size())
    means.to_csv(dest / 'metrics.csv')
    pairs = [((arm, kind), ('core', kind)) for arm, kind in [('expanded','graph'), ('expanded','fusion'), ('proxy_restricted','fusion')]]
    pairs += [(('expanded', 'fusion'), ('reference', kind)) for kind in ('text', 'popularity', 'gene_transfer')]
    pairs += [(('expanded','fusion'), (arm,'fusion')) for arm in ['matched_rewire', *[f'without_{g}' for g in GROUPS]]]
    for arm, model in means.index:
        if ':' not in arm:
            continue
        group, budget = arm.split(':')
        if group in GROUPS:
            pairs += [((arm, model), ('budget_base', model)), ((arm, model), (f'{group}_rewired:{budget}', model))]
        elif group == 'validation_policy':
            pairs.extend(((arm, model), (f'{control}:{budget}', model)) for control in ('random', 'degree', *GROUPS))
    records = []
    rng = np.random.default_rng(seed)
    columns = ['ap', 'recall_at_20', 'zero_training_drug_recall_at_20']
    for left, right in pairs:
        if left not in means.index or right not in means.index:
            continue
        diff = per_disease.xs(left, level=['arm', 'model'])[columns] - per_disease.xs(right, level=['arm','model'])[columns]
        for metric in columns:
            delta = diff[metric].dropna().to_numpy()
            if not len(delta):
                continue
            draws = rng.choice(delta, size=(2000, len(delta)), replace=True).mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            records.append({'left_arm': left[0], 'left_model': left[1], 'right_arm': right[0],
                'right_model': right[1], 'metric': metric, 'diseases': len(delta), 'mean_delta': delta.mean(),
                'descriptive_ci_low': lo, 'descriptive_ci_high': hi, 'improved': int((delta > 0).sum()),
                'worsened': int((delta < 0).sum())})
    pd.DataFrame(records).to_csv(dest / 'paired_contrasts.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stages', type=int, nargs='+', choices=(1,2,3), default=[1,2,3])
    parser.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[17])
    parser.add_argument('--epochs', type=int, default=64)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--budget-seed', type=int, default=20261118)
    parser.add_argument('--budget-fractions', type=float, nargs='+', default=[.25,.5,.75,1.])
    parser.add_argument('--cases-per-fold', type=int, default=3)
    parser.add_argument('--controls-per-case', type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.width, args.cases_per_fold, args.controls_per_case) < 1:
        parser.error('Training and intervention limits must be positive')
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.budget_seed < 0:
        parser.error('Seeds must be non-negative and each initialization seed unique')
    torch.set_num_threads(min(8, torch.get_num_threads()))
    exp = Experiment(args)
    previous = exp.out / 'per_disease.csv'
    for stage in sorted(set(args.stages)):
        (stage_one, stage_two, stage_three)[stage-1](exp)
        frame = exp.results()
        if previous.exists():
            frame = pd.concat([pd.read_csv(previous), frame], ignore_index=True)
        frame = frame.drop_duplicates(['arm','model','fold','seed','partition','disease'], keep='last')
        frame.to_csv(previous, index=False)
        summarize(frame, exp.out, args.budget_seed)


if __name__ == '__main__':
    main()
