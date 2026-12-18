# Which graph connections help retrieve recorded treatments?

In this Hetionet study, transferring treatments between diseases with shared genes outperformed the graph–text ranker. To test how much that result depended on the particular genes involved, we rewired disease–gene links while preserving node degrees.

[Full results](results/README.md) · [Rewiring controls](results/gene_evidence/transfer/means.csv) · [Shortlist analysis](results/shortlist/matrix_summary.csv)

## What the controls reveal

| Gene-transfer experiment | Mean average precision |
| --- | ---: |
| Recorded disease–gene links | **0.2383** |
| Degree-preserving rewiring | 0.1293 |
| Ranking by training treatment frequency | 0.1272 |

Across six overlapping five-fold disease partitions, rewiring brought gene transfer close to the frequency baseline. The comparison suggests that the identities of the connected genes carry information beyond the number of links.

**Where does reranking help?** With one visible gene per held-out disease, reranking with target and graph–text evidence raised the mean number of recorded treatments in the top 20 from **1.28 to 2.05**. With all available genes the change was much smaller, from **3.38 to 3.44**.

## Evaluation

The study holds out treatment labels by disease and ranks 1,552 compounds for each of 77 diseases with 755 recorded treatment links in total. Treatment and palliation edges are excluded from graph inputs. Unrecorded pairs remain unlabelled. The outcome is recovery of documented associations. Clinical efficacy and causal mechanisms require independent evidence.

## Run

Use Python 3.11. Install the PyTorch build for your CPU or CUDA environment, then install the Python dependencies. The reorganized code was checked with PyTorch 2.14.0 and the package versions in the requirements file.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments smoke
```

Run the observed experimental settings from the repository root:

```sh
python -m experiments graph
python -m experiments controls
python -m experiments gene-evidence
python -m experiments shortlist
```

<details>
<summary>Code, data and archived results</summary>

| Path | Contents |
|---|---|
| [`src/`](src/) | Frozen data loader, relationship-aware graph/text ranker, gene-transfer baseline, and ranking metrics. |
| [`data/`](data/README.md) | Hetionet snapshot, treatment labels, name embeddings, frozen disease splits, and the mapped DrugMechDB evaluation set. |
| [`experiments/`](experiments/) | Graph comparison, controlled rewiring and path interventions, disease–gene controls, and shortlist reranking. |
| [`results/`](results/README.md) | Integrated report, measured effect sizes, and supporting tables. |
| [`tests/`](tests/) | CPU checks for edge budgets, degree preservation, path cuts, and restoration. |
| `outputs/` | Local DR05 poster and newly generated run files. |

Generated runs are written to `outputs/runs/`. Use a new output directory for changes to inputs, seeds or model settings. The tracked tables document the original experiments.

</details>
