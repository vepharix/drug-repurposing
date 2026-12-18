# Frozen inputs

| Directory | Contents |
|---|---|
| `hetionet/` | The retained Hetionet v1.0 node and compressed edge tables, with 47,031 nodes and 2,250,197 edges. |
| `labels/` | Candidate identifiers and 755 recorded treatment pairs. The latter supply the evaluation labels. |
| `embeddings/` | Existing 768-dimensional frozen BioLinkBERT entity-name vectors and the identifier-to-row index. |
| `splits/` | Five reference folds, five repeated five-fold partitions, and the shortlist split assignments. The four family holdouts retain the original assignment from Disease Ontology release 2026-10-29. |
| `external/` | The existing non-overlap mapping to Hetionet identifiers, including the primary cohort of 98 treatment pairs across 13 diseases. |

Source publications are [Hetionet](https://doi.org/10.7554/eLife.26726), [BioLinkBERT](https://doi.org/10.18653/v1/2022.acl-long.551), and [DrugMechDB](https://doi.org/10.1038/s41597-023-02534-z). Use the [Hetionet data documentation](https://github.com/hetio/hetionet) and [DrugMechDB repository](https://github.com/SuLab/DrugMechDB) for upstream attribution and reuse terms. The result manifests record the hashes and paths used at the time of execution. See [result provenance](../results/README.md#provenance).
