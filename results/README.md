# Experimental results

Can a model prioritize recorded therapies for a disease while its treatment labels are held out, and which evidence contributes? Each internal held-out disease is ranked against the same 1,552 compounds. The evaluation averages Average Precision (AP) and Recall@20 across diseases. Recall@20 is the proportion of a disease’s recorded therapies recovered in the first 20 positions. Unrecorded pairs are unlabelled.

## Graph coverage and fusion

| Scoring method | Macro AP | Recall@20 |
|---|---:|---:|
| Graph only, core relations | 0.0270 | 4.37% |
| Graph only, expanded relations | 0.0835 | 15.31% |
| Graph and text, core relations | 0.0842 | 13.96% |
| Graph and text, expanded relations | 0.0956 | 17.03% |
| Names only | 0.1029 | 17.56% |
| Training treatment frequency | 0.1265 | 26.17% |
| Disease–gene treatment transfer | 0.2353 | 36.57% |

Going from three to 22 background relation types improved graph-only retrieval more than fusion. Gene transfer ranked highest on this protocol. Its Recall@20 for treatments involving compounds absent from the training folds was 0%. The corresponding expanded-fusion result was 2.46%. [Graph metrics](graph/metrics.csv)

## Connection identity and evidence budgets

The equal-budget comparison adds 723, 1,446, 2,170 or 2,893 edges per relation group from a common background. Its paired controls distinguish the value of adding edges from the value of retaining their recorded endpoints. In the two-draw confirmation, separately rewiring disease–gene edges reduced fusion AP by 0.0211. The descriptive 95% interval for recorded minus rewired was 0.0062 to 0.0386. Drug-target rewiring had opposite AP directions across the two draws. Frozen-model path cuts rarely moved ranks differently from matched cuts. [Budget contrasts](graph/paired_contrasts.csv) · [Controlled comparisons](graph_controls/paired_contrasts.csv) · [Path intervention summary](graph_controls/local_summary.csv)

Across six overlapping five-fold disease partitions, weighted gene transfer obtained mean AP of 0.2383 with recorded disease–gene links, 0.1293 with degree-preserving rewiring, and 0.1272 for training treatment frequency. Shuffling treatment lists across comparably sized donor lists also reduced retrieval. Fixed-epoch fusion controls were more sensitive to training seed and epoch. [Transfer metrics](gene_evidence/transfer/means.csv) · [Donor control](gene_evidence/transfer/donor_contrasts.csv) · [Fixed-epoch fusion](gene_evidence/fusion/contrasts.csv)

## Sparse genes and top-20 reranking

With one visible gene per test disease, target and graph–text reranking increased the mean number of recorded treatments recovered in the top 20 from 1.28 to 2.05. With all available genes the increase was from 3.38 to 3.44. The comparison matrix records both newly recovered and displaced treatments. On the retrospective DrugMechDB cohort, target overlap alone recovered 23 of 98 mapped pairs. Of those hits, 22 involved drugs outside the reference treatment lists and 19 came from two diseases. [Full matrix](shortlist/matrix_summary.csv) · [Paired intervals](shortlist/disease_paired_intervals.csv) · [External drug-level audit](shortlist/external_ranks.csv)

The results reflect one Hetionet snapshot. Repeated partitions share the same diseases, the external cohort is small, and some comparisons used few initializations or graph draws. These experiments assess ranking behavior and recovery of recorded associations. Clinical efficacy and causal mechanisms require independent evidence.

## Provenance

The archived result tables retain the numbers and protocols from the completed runs. The manifests preserve original input paths and hashes, which can be inspected at [source commit ecd752d](https://github.com/vepharix/graph-text-drug-repurposing/tree/ecd752dca1b5fb0a09cb8136b7854578c0f16170). The original full graph run’s score and checkpoint archive is available in the [reference artifact release](https://github.com/vepharix/graph-text-drug-repurposing/releases/tag/evidence-study-20261118-seed17).
