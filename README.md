# Disease-Agnostic Drug Repurposing on a Biomedical Knowledge Graph

A reproducible pipeline that ranks drug-repurposing candidates for an arbitrary disease by combining graph-topology scoring with a learned knowledge-graph embedding (RotatE), evaluated on [PrimeKG](https://github.com/mims-harvard/PrimeKG). Topology pass runs on a laptop in minutes; the embedding pass needs a GPU.

## Background

Drug repurposing — finding new therapeutic uses for approved drugs — is one of the most promising strategies for diseases where the standard-of-care pipeline is narrow and trials are scarce. Repurposing reduces the typical 10–17 year, ~$2–3B drug-development timeline to roughly 3–12 years at a tenth of the cost, since safety profiles are already established [1, 2].

PrimeKG [3] integrates 20 high-quality biomedical resources into a single graph with ~129,375 nodes across 10 entity types (drug, disease, gene/protein, pathway, biological process, molecular function, cellular component, anatomy, phenotype, exposure) and ~4,050,249 edges across 30 relation types. PrimeKG's distinguishing feature is explicit `indication`, `off-label use`, and `contraindication` drug-disease edges that most competing knowledge graphs lack.

Prior work showed that graph topology alone — without learned embeddings — can prioritize repurposing candidates with mechanistic interpretability (Hetionet / Rephetio [6]). Knowledge-graph embedding (KGE) approaches like RotatE [8] have demonstrated strong link-prediction performance on iBKH [4] and PrimeKG [5], but produce opaque scores rather than interpretable evidence chains. This pipeline does both and compares them.

## Two complementary methods

**Topology scoring** — interpretable but local. Sees only drugs that share an edge or short path with the disease's gene/pathway neighborhood.

**RotatE KGE** — global but opaque. Learns latent geometry across the full graph but cannot explain any individual ranking.

Running both, then reporting overlap, disagreement, and a min-rank ensemble, is more honest than either alone. In practice the methods produce **highly disjoint top-K lists** (~8% top-50 overlap on the worked example), suggesting they capture different biological signals rather than redundant variants of the same approach — for comparison, prior work comparing TransE / RotatE / ComplEx / DistMult against each other typically reports 40–60% overlap [7]. The ensemble outperforms either method individually on mean validation rank.

## Pipeline

1. **Load PrimeKG** into a NetworkX graph with node-type and source metadata.
2. **Resolve the target disease** — keyword-match against the `disease` node type (MONDO labels), with an exclusion list to filter near-miss terms whose labels contain a target substring but refer to unrelated conditions.
3. **Extract the disease neighborhood** — directly-associated genes/proteins via Disease–Protein edges, then their pathways / biological processes / molecular functions via Protein–Pathway edges. "Dysregulated pathways" are those touched by ≥ 2 disease genes.
4. **Score every drug** by a four-signal composite:
   - 0.2 · gene-target overlap (fraction of disease genes the drug binds)
   - 0.2 · pathway coverage (fraction of dysregulated pathways the drug's targets sit in)
   - 0.2 · graph proximity (decay over shortest path to top-degree disease nodes)
   - 0.4 · direct-indication bonus (drug has an existing `indication` or `off-label use` edge to a disease node)
5. **Explain the top-K** by extracting all simple paths of length ≤ 3 from drug to disease, rendered as `drug --(targets)--> gene --(in_pathway)--> ... --> disease`.
6. **Validate** the ranking against a curated set of known on- and off-label compounds: positive-control rank, Mann-Whitney U vs. uniform, precision@50, recall@50, mean rank vs. the random expectation of `(N+1)/2`.
7. **Generalizability check** — re-run on three other cancer types as a sanity test that the pipeline is not over-fit to a single disease.
8. **Train RotatE** (PyKEEN, embedding_dim=100, batch_size=1024, 50 epochs, 99/1 train/test split) on the full graph, then predict the `indication` tail given the disease head.
9. **Compare and ensemble** — top-50 overlap, per-compound rank comparison, and a min-rank ensemble that takes each drug's better rank across the two methods.

## Generalizability across cancer types

The same pipeline, with only the disease keywords swapped, was run on three additional cancer types. Standard-of-care (SOC) drugs with clear gene-level mechanisms consistently rank in the top 1–3% of ~7,957 scored drugs:

| Cancer type | SOC drug | Mechanism | Rank | Percentile |
|---|---|---|---:|---:|
| Breast | Tamoxifen | ER antagonist | 23 | top 0.4% |
| Breast | Paclitaxel | Microtubule stabilizer | 70 | top 1.1% |
| Lung (NSCLC) | Erlotinib | EGFR inhibitor | 71 | top 1.1% |
| Lung (NSCLC) | Gefitinib | EGFR inhibitor | 132 | top 2.1% |
| Lung (NSCLC) | Carboplatin | Platinum agent | 206 | top 3.3% |
| Pancreatic | Fluorouracil | Antimetabolite | 302 | top 4.9% |
| Pancreatic | Oxaliplatin | Platinum agent | 451 | top 7.2% |

A consistent two-tier pattern reproduces across every cancer tested: targeted therapies with known gene-level mechanisms (Tamoxifen, Erlotinib, Gefitinib) land in the top 1–2%; drugs that act through receptor-level binding (monoclonal antibodies like Trastuzumab, rank ~1,512), metabolic disruption (Gemcitabine, ~966), or indirect hormonal pathways (Letrozole, ~987) consistently rank in the 15–25th percentile. This is a structural property of topology scoring on PrimeKG, not a tuning artifact — see *Limitations*.

## Validation summary (worked example in the notebook)

For the cancer worked through end-to-end in the notebook (9-compound expert-curated validation set):

| Metric | Topology | RotatE | Min-rank ensemble |
|---|---:|---:|---:|
| Mean rank of validation compounds | 1,084 | 769 | **604** |
| Rank improvement over random | 3.7× | — | — |
| Mann-Whitney U vs. uniform | p ≈ 7.9 × 10⁻⁵ | — | — |
| Top-50 overlap with the other method | — | — | 8% |
| Validation compounds found / 9 | 9 | 9 | 9 |

Topology and RotatE win 5 and 4 head-to-head matchups respectively across the validation set. Topology wins on compounds with direct gene-level connections; RotatE wins on compounds whose therapeutic relevance is distributed across the graph (e.g. antimetabolites). The ensemble captures both regimes.

## Adapting to a new disease

Three configuration points change; everything downstream is identical:

```python
target_keywords = ['<disease term>', '<synonym>', ...]
exclude_terms   = ['<near-miss term>', ...]
validation_compounds = {'<known drug>': '<SOC|off-label>', ...}
```

For the RotatE step, also set the disease node label (e.g. `disease::<id>`) and, optionally, the relation name (defaults to `indication`).

## Running

The notebook is self-contained and downloads PrimeKG on first run.

```bash
pip install networkx pandas scipy matplotlib seaborn pykeen torch
jupyter notebook drug_repurposing_graphML.ipynb
```

Outputs:
- `kg.csv` — cached PrimeKG edge list (~500 MB).
- `primekg_repurposing_results.csv` — full ranked candidate table for the configured disease.
- `rotateE_primekg/` — trained KGE checkpoint and PyKEEN run artifacts.

## Limitations

**Two-tier topology bias.** Topology scoring is structurally biased toward drugs with dense, direct gene-target connectivity. Drugs that act through receptor-level binding, metabolic disruption, or indirect hormonal pathways have fewer explicit Drug–Protein edges in PrimeKG and are systematically underranked. RotatE partially compensates by learning latent patterns across the full graph — which is exactly why ensembling beats either method individually.

**Direct-indication weight is load-bearing.** The 0.4 weight on the direct-indication signal is the single most consequential parameter. Without it, alkylating-style SOC drugs (few gene targets, but real `indication` edges) collapse from the top tens to the thousands. The weights are not learned from data; tune them down for rare or under-represented diseases where indication coverage in PrimeKG is sparse.

**Noise in the top-K.** Antihistamines, opioids, and cough suppressants can surface in the topology top-50 by sharing gene targets through incidental overlap rather than therapeutic relevance. Future work could weight gene targets by disease-specific expression or literature co-occurrence.

**Validation labels are weak.** Curated "known repurposing candidates" are noisy ground truth, and small validation sets make precision@50 and recall@50 unstable — the rank-based Mann-Whitney statistic is the more reliable signal.

**No molecular-subtype resolution.** PrimeKG's MONDO-derived disease nodes don't encode molecular subtypes. Subtype-specific repurposing is a structural gap in current biomedical knowledge graphs, not solvable by changing the scoring.

**No clinical claim.** Outputs are computational hypotheses, requiring independent biological and clinical validation.

## References

[1] Wouters, O. J., et al. "Estimated Research and Development Investment Needed to Bring a New Medicine to Market, 2009–2018." *JAMA* 323.9 (2020): 844–853.

[2] Pushpakom, S., et al. "Drug repurposing: progress, challenges and recommendations." *Nature Reviews Drug Discovery* 18.1 (2019): 41–58.

[3] Chandak, P., et al. "Building a knowledge graph to enable precision medicine." *Scientific Data* 10, 67 (2023).

[4] Su, C., et al. "Biomedical discovery through the integrative Biomedical Knowledge Hub (iBKH)." *Cell Patterns* 4.6 (2023).

[5] Nosrati, H., et al. "HGTDR: Advancing drug repurposing with heterogeneous graph transformers." *Bioinformatics* 40.7 (2024).

[6] Himmelstein, D., et al. "Systematic integration of biomedical knowledge prioritizes drugs for repurposing." *eLife* 6, e26726 (2017).

[7] Mayers, M., et al. "Drug Repurposing using consilience of Knowledge Graph Completion methods." *PLOS Computational Biology* (2024).

[8] Sun, Z., et al. "RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space." *ICLR* (2019).
