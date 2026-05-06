# Disease-Agnostic Drug Repurposing on a Biomedical Knowledge Graph

A reproducible pipeline that ranks drug-repurposing candidates for an arbitrary disease by combining graph-topology scoring with a learned knowledge-graph embedding (RotatE), evaluated on [PrimeKG](https://github.com/mims-harvard/PrimeKG).

The pipeline takes a disease name (or set of name keywords) and returns a ranked list of approved drugs scored on four mechanistic signals, with interpretable drug→gene→pathway→disease paths for the top candidates and a head-to-head comparison against a learned KGE baseline.

## Why two methods

Topology scoring is **interpretable but local** — it can only see drugs that share an edge or short path with the disease's gene/pathway neighborhood. RotatE is **global but opaque** — it learns latent geometry across the whole graph but cannot explain a ranking. Running both and reporting their overlap, disagreement, and a min-rank ensemble gives a more honest picture than either alone.

## Pipeline

1. **Load PrimeKG** (~8M edges, ~130k nodes) into a NetworkX graph with node-type and source metadata.
2. **Resolve the target disease** — keyword-match against the `disease` node type, with an exclusion list to filter near-miss terms.
3. **Extract the disease neighborhood** — directly-associated genes/proteins, then their pathways / biological processes / molecular functions; "dysregulated pathways" are those touched by ≥2 disease genes.
4. **Score every drug** by a composite signal:
   - 0.2 · gene-target overlap (fraction of disease genes the drug binds)
   - 0.2 · pathway coverage (fraction of dysregulated pathways the drug's targets sit in)
   - 0.2 · graph proximity (decay over shortest path to top-degree disease nodes)
   - 0.4 · direct-indication bonus (already linked to the disease in PrimeKG)
5. **Explain the top-K** by extracting all simple paths of length ≤ 3 from drug to disease and rendering them as `drug --(targets)--> gene --(in_pathway)--> ... --> disease`.
6. **Validate** the ranking against a curated list of known on- and off-label compounds for the disease (Mann-Whitney U vs. uniform, precision@50, recall@50, rank improvement over random).
7. **Generalizability check** — re-run the same scoring on three other cancer types as a sanity test that the pipeline is not over-fit to one disease.
8. **Train RotatE** (PyKEEN, embedding_dim=100, 50 epochs) on the full graph and predict the `indication` tail given the disease head.
9. **Compare and ensemble** — top-50 overlap, per-compound rank comparison, min-rank fusion.

## Adapting to a new disease

Three things change; everything downstream is identical:

```python
target_keywords = ['<disease term>', '<synonym>', ...]
exclude_terms   = ['<near-miss term>', ...]
validation_compounds = {'<known drug>': '<SOC|off-label>', ...}
```

For the RotatE step, also set the disease node label, e.g. `disease::<id>`, and (optionally) the relation name (defaults to `indication`).

## Running

The notebook is self-contained and downloads PrimeKG on first run. RotatE training assumes a CUDA GPU; the topology pipeline is CPU-only and finishes in a few minutes on a laptop.

```bash
pip install networkx pandas scipy matplotlib seaborn pykeen torch
jupyter notebook drug_repurposing_graphML.ipynb
```

Outputs:
- `kg.csv` — cached PrimeKG edge list (~500 MB).
- `primekg_repurposing_results.csv` — full ranked candidate table for the configured disease.
- `rotateE_primekg/` — trained KGE checkpoint and PyKEEN run artifacts.

## Data

[PrimeKG](https://zitniklab.hms.harvard.edu/projects/PrimeKG/) (Chandak et al., 2023) — a precision-medicine knowledge graph integrating 20 biomedical resources across diseases, drugs, genes/proteins, pathways, biological processes, molecular functions, anatomy, and phenotypes.

## Limitations

- **Validation labels are weak.** "Known repurposing candidates" curated from the literature are noisy ground truth — the same compound may rank differently across diseases for legitimate biological reasons.
- **PrimeKG bias.** The `indication` edge is heavily skewed toward well-studied diseases; the indication-bonus weight (0.4) reflects this and should be tuned down for rare or under-represented diseases.
- **Single-disease framing.** The pipeline scores drugs against one disease at a time; multi-disease or contraindication-aware scoring is out of scope.
- **No clinical claim.** Outputs are hypothesis-generating only.
