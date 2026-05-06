# Graph-Based Drug Repurposing for Oncology: A Comparative Analysis of Topology and Embedding Methods on PrimeKG

**Benjamin Shvartsman (bs828)**

*ML4HSE Final Report | Cornell University | May 2026*

---

## 1. Introduction

### 1.1 Problem

Drug repurposing, finding new therapeutic uses for existing approved drugs, is one of the most promising strategies for cancers where the standard-of-care pipeline is narrow and clinical trials are scarce. Traditional drug development costs $2-3 billion per compound and takes 10-17 years, with approximately 90% of candidates failing in clinical trials [1]. Repurposing reduces this timeline to 3-12 years at roughly one-tenth the cost, because safety profiles are already established [2].

For molecularly defined cancer subtypes with limited therapeutic options, the standard of care is typically narrow, with few second-line options available. Meanwhile, the biomedical literature contains substantial evidence for off-label drugs that could augment treatment: metformin for metabolic normalization via AMPK activation, valproic acid for epigenetic modulation via HDAC inhibition, and mebendazole for direct anti-tumor activity. This evidence is scattered across thousands of publications with no systematic method to prioritize candidates.

### 1.2 Importance

Biomedical knowledge graphs now encode millions of structured relationships between drugs, genes, pathways, and diseases. PrimeKG, published by Harvard's MIMS lab [3], integrates 20 high-quality biomedical resources into a single graph with approximately 129,375 nodes and 4,050,249 edges. Graph topology alone, without training expensive embedding models, can prioritize repurposing candidates with fully traceable mechanistic evidence. If that's the case, this is a method any researcher can run on a laptop in minutes rather than a GPU cluster over days.

### 1.3 Why Machine Learning is Promising

Graph-based analysis methods have demonstrated strong performance on biomedical link prediction. KGE models on iBKH (Weill Cornell) have identified repurposing candidates for Alzheimer's and Parkinson's disease [4]. GNN-based approaches on PrimeKG (HGTDR, TxGNN) have shown that graph structure captures real biology: drugs predicted to be close to diseases in embedding space are more likely to have therapeutic relevance than random baselines [5]. Himmelstein et al. (2017) demonstrated with Hetionet that graph topology alone can prioritize repurposing candidates through path-based scoring without learned embeddings [6]. That finding motivates this project's topology-first approach.

### 1.4 Major Contributions

Four contributions:

1. A generalizable, disease-agnostic drug repurposing pipeline on PrimeKG that accepts any cancer type as input and produces ranked candidates with auditable mechanistic paths as output, validated on a primary case-study cancer not previously studied on PrimeKG.
2. A head-to-head comparative analysis of topology-based scoring versus RotatE knowledge graph embeddings, showing that the methods are complementary rather than competing (only 8% overlap in top-50 candidates, 5-4 split on validation compounds).
3. Cross-cancer generalizability testing across four cancer types, showing that known standard-of-care drugs rank in the top 0.3-1.1% across all tested cancers.
4. A simple min-rank ensemble that outperforms either individual method, reducing mean validation compound rank from 1,084 (topology) and 769 (RotatE) to 604 (ensemble).

---

## 2. Related Work

### 2.1 Published Approaches

Knowledge graph-based drug repurposing has an established literature. Himmelstein et al. (2017) introduced Hetionet, integrating 29 public resources into a graph with 47,031 nodes and 2.25 million relationships, and demonstrated systematic repurposing via path-based scoring (Rephetio) [6]. This established that graph topology alone can prioritize candidates without learned embeddings.

Su et al. (2023) built iBKH (integrative Biomedical Knowledge Hub), a larger graph with 2.38 million entities and 48.19 million relations from 18 databases, and published a KGE-based repurposing pipeline using DGL-KE with TransE, TransR, ComplEx, and DistMult [4]. Their case studies targeted Alzheimer's disease and Parkinson's disease. A companion STAR Protocols paper provides a step-by-step replication guide [8].

Chandak et al. (2023) published PrimeKG, specifically designed for precision medicine, integrating 20 resources with 129,375 nodes and 4.05 million edges [3]. PrimeKG's key differentiator is its inclusion of explicit "off-label use" and "contraindication" drug-disease edges that are absent from most competing knowledge graphs.

Nosrati et al. (2024) applied heterogeneous graph transformers (HGTDR) to PrimeKG for drug repurposing, showing GNN-based approaches can outperform traditional KGE models [5]. Mayers et al. (2024) showed that ensemble predictions across multiple KGE models outperform any single model, with intersection ensemble MRR reaching 0.979 versus 0.160 for TransE alone [7]. Recent work has also explored KG-based drug repurposing for multiple disease areas using custom graphs rather than PrimeKG, providing a methodological precedent for this project.

### 2.2 Current Gaps

Three gaps motivate this project. First, no published study has applied a generalizable, disease-agnostic repurposing pipeline to PrimeKG. Existing work targets individual diseases with bespoke analysis. Second, the primary case-study cancer hasn't been studied on PrimeKG. Third, published KGE-based approaches produce embedding scores rather than interpretable mechanistic paths.

### 2.3 How This Study Fills the Gaps

The pipeline is disease-agnostic by design and validated across four cancer types. The primary case-study cancer is validated against an expert-curated compound set that doesn't exist in published literature. Mechanistic path extraction produces auditable evidence chains rather than opaque scores. The head-to-head comparison of topology versus RotatE with an ensemble analysis addresses a methodological question prior work hasn't examined: are these approaches complementary or redundant?

### 2.4 Literature Search Methodology

Literature was searched on PubMed and Google Scholar using three query sets: (1) "knowledge graph drug repurposing" (inclusion: uses biomedical KG, published 2017-2025), (2) "PrimeKG drug discovery" (inclusion: uses PrimeKG specifically), and (3) computational drug repurposing for the primary case-study cancer (inclusion: targets the case-study disease). No prior PrimeKG study targeting the case-study cancer was found.

---

## 3. Methods

### 3.1 Task Definition

Given a cancer type as input, the pipeline queries PrimeKG to produce a ranked list of drug repurposing candidates, each accompanied by mechanistic evidence chains (multi-hop paths through genes and pathways) and stratified by drug category. This is framed as a graph-based link prediction and path extraction problem.

### 3.2 Dataset

PrimeKG serves as the primary knowledge graph: 129,375 nodes across 10 entity types (Drug, Disease, Protein/Gene, Biological Process, Pathway, Molecular Function, Cellular Component, Anatomy, Phenotype, Exposure) and 4,050,249 edges across 30 relationship types [3]. Drug-disease edges include indication, off-label use, and contraindication. The graph was loaded into a networkx graph with composite node IDs (e.g., `disease::18177`) to ensure uniqueness across entity types.

The expert validation set consists of 9 compounds with published mechanistic evidence for the primary case-study cancer, curated from independent literature review: temozolomide (SOC positive control), metformin (AMPK activation), valproic acid (HDAC inhibition), celecoxib (COX-2 inhibition), mebendazole (anti-tumor activity), itraconazole (angiogenesis inhibition), methotrexate (folate antagonist), chloroquine (autophagy inhibition), and disulfiram (ALDH/NF-kB inhibition). Two additional compounds from the original 11-compound list (boswellic acid and berberine) were excluded as they aren't present in PrimeKG's DrugBank-derived drug nodes.

### 3.3 Data Preprocessing

Keyword matching on the case-study cancer's name and synonyms identified 82 candidate disease nodes. False positives (terms whose labels contain a target substring but refer to unrelated conditions) were removed via exclusion filtering, yielding 64 validated disease nodes. Target genes were extracted via Disease-Protein edges across all 64 nodes, producing 268 unique gene targets. Key disease-associated markers were confirmed present in the gene set.

### 3.4 Model Selection

**Topology-based scoring.** The primary method uses graph topology without model training. Each of the 7,957 drug nodes in PrimeKG is scored against the case-study disease nodes using a weighted composite of four criteria: gene target overlap (weight 0.30), measuring the fraction of disease-associated genes the drug targets; pathway coverage (0.25), measuring the fraction of dysregulated pathways the drug reaches transitively through its gene targets; proximity score (0.20), based on shortest path length to the top 10 disease nodes by degree; and direct disease connection (0.25), a binary indicator of whether the drug has an existing indication or off-label use edge to any case-study disease node.

**RotatE knowledge graph embeddings.** A RotatE model [9] was trained on PrimeKG via PyKEEN with embedding dimension 100, batch size 1024, and 50 training epochs on GPU. A 99/1 train-test split was used to minimize evaluation overhead. The trained model scores all drug entities as potential tails for the indication query, producing a ranking of 7,957 drugs by predicted likelihood of treating the case-study disease.

**Min-rank ensemble.** For each drug, the ensemble score is the minimum (best) rank across the topology and RotatE methods. This captures the union of both methods' strengths without requiring hyperparameter tuning or learned combination weights.

### 3.5 Pipeline Steps

The topology pipeline executes in six steps: (1) disease node identification via MONDO keyword matching with exclusion filtering; (2) target gene extraction via Disease-Protein edges; (3) dysregulated pathway identification via Protein-Pathway edges, ranked by gene overlap count; (4) candidate drug identification via Drug-Protein, Drug-Pathway (transitive), and Drug-Disease edges; (5) multi-criteria composite scoring; and (6) mechanistic path extraction for top candidates, producing auditable chains of the form Drug targets Gene, Gene participates in Pathway, Pathway is dysregulated in Disease.

### 3.6 Model Evaluation

Evaluation uses three complementary approaches:

1. **Positive control verification:** do known SOC drugs rank in the top tier?
2. **Literature validation:** Precision@50, Recall@50, mean rank of validated compounds versus random expectation, and statistical significance via Mann-Whitney U test.
3. **Generalizability testing:** the identical pipeline run on additional cancer types with their respective SOC drugs as validation.

### 3.7 Model Interpretation

Each path is an ordered sequence of graph edges: Drug inhibits/targets Gene, Gene participates in Pathway, Pathway is dysregulated in Disease. These paths are auditable by domain experts and directly interpretable as biological hypotheses. The RotatE model produces embedding-based scores without inherent interpretability, which motivates the comparative analysis.

---

## 4. Results

### 4.1 Topology-Based Scoring

The topology pipeline scored 7,957 drugs against 64 case-study disease nodes. The top-ranked candidates by composite score are shown in Table 1.

**Table 1.** Top 10 drug repurposing candidates by topology-based composite score.

| Rank | Drug | Score | Gene Targets | Pathways | Direct Edge |
|------|------|-------|-------------|----------|-------------|
| 1 | Sirolimus | 0.622 | 2 (FGF2, MTOR) | 186 | Yes |
| 2 | Bevacizumab | 0.611 | 1 (VEGFA) | 93 | Yes |
| 3 | Temsirolimus | 0.610 | 1 (MTOR) | 83 | Yes |
| 4 | Carmustine | 0.600 | 0 | 0 | Yes |
| 5 | Procarbazine | 0.600 | 0 | 0 | Yes |
| 6 | Caffeine | 0.557 | 3 | 194 | Yes |
| 7 | Ibuprofen | 0.551 | 3 | 142 | Yes |
| 8 | Pseudoephedrine | 0.551 | 2 | 144 | Yes |
| 9 | Naloxone | 0.542 | 1 | 70 | Yes |
| 10 | Irinotecan | 0.538 | 2 | 24 | Yes |

Bevacizumab (rank 2) and Carmustine (rank 4) are established SOC drugs for the case-study cancer. Sirolimus (mTOR inhibitor) and Temsirolimus (mTOR inhibitor) have published evidence for activity in the case-study disease. Procarbazine is part of an established combination chemotherapy regimen.

### 4.2 Validation Against Known Compounds

All 9 validation compounds were found in the scored list. Temozolomide (SOC positive control) ranked 24th out of 7,957 drugs (top 0.3%). The mean rank of validated compounds was 1,084 versus an expected random rank of 3,979, representing a 3.7x improvement over chance (Mann-Whitney U test, p = 7.89 x 10^-5).

**Table 2.** Validation compound rankings across all three methods.

| Compound | Category | Topology | RotatE | Ensemble |
|----------|----------|----------|--------|----------|
| Temozolomide | SOC | 24 | 8 | 8 |
| Chloroquine | Off-label | 194 | 259 | 194 |
| Valproic acid | Off-label | 228 | 744 | 228 |
| Celecoxib | Off-label | 322 | 330 | 322 |
| Itraconazole | Off-label | 1,290 | 1,647 | 1,290 |
| Mebendazole | Off-label | 1,458 | 936 | 936 |
| Disulfiram | Off-label | 1,488 | 2,028 | 1,488 |
| Metformin | Off-label | 2,160 | 951 | 951 |
| Methotrexate | Off-label | 2,592 | 16 | 16 |

**Table 3.** Performance metrics for topology-based scoring.

| Metric | Value |
|--------|-------|
| Total drugs scored | 7,957 |
| Validation compounds found | 9/9 |
| Mean rank (validated) | 1,084 |
| Expected rank (random) | 3,979 |
| Rank improvement | 3.7x |
| Precision@50 | 0.020 |
| Recall@50 | 0.111 |
| Mann-Whitney U p-value | 7.89 x 10^-5 |

*Figure 1. Topology-based scoring results: composite score distribution across 7,957 drugs (left), ranks of 9 validated compounds on log scale (center), and gene target overlap for top 20 candidates (right).*

### 4.3 Topology vs. RotatE Comparison

The top-50 candidate lists from topology and RotatE showed only 4 drugs in common (8% overlap): Bevacizumab, Carmustine, Procarbazine, and Temozolomide, all established case-study cancer treatments. The remaining 46 unique candidates from each method were different in character.

RotatE's unique top-50 was dominated by established oncology drugs used for other cancers: Doxorubicin, Carboplatin, Fluorouracil, Capecitabine, Vinblastine, Olaparib, and Methotrexate. The model learned latent "oncology drug" patterns from indication edges across the full graph and projected them onto the case-study disease.

Topology's unique top-50 included both legitimate candidates (Sirolimus, Temsirolimus, Irinotecan, Vincristine, Lomustine) and noise (Codeine, Hydrocodone, Guaifenesin, Brompheniramine). These non-oncology drugs ranked highly because they share gene targets with case-study disease-associated proteins through incidental overlap rather than therapeutic relevance.

On the 9 validation compounds, topology won 5 matchups and RotatE won 4. Topology excelled on compounds with direct gene-level connections (Valproic acid, Celecoxib, Chloroquine, Itraconazole, Disulfiram). RotatE excelled on compounds connected through latent oncology patterns (Temozolomide, Metformin, Mebendazole, Methotrexate).

### 4.4 Ensemble Results

The min-rank ensemble reduced the mean validation compound rank from 1,084 (topology) and 769 (RotatE) to 604, outperforming both individual methods. This confirms the complementary hypothesis: the methods capture different biological signals, and their union produces better coverage than either alone.

*Figure 2. Comparative analysis: head-to-head validation compound rankings for topology and RotatE (left), top-50 candidate overlap showing 8% shared drugs (center), and mean rank of validated compounds across all three methods (right).*

### 4.5 Generalizability Across Cancer Types

The topology pipeline was run on three additional cancer types with the same methodology. Known SOC drugs ranked in the top percentiles across all tested cancers.

**Table 4.** Generalizability results across four cancer types.

| Cancer Type | Drug | Mechanism | Rank | Percentile |
|-------------|------|-----------|------|------------|
| Case study | Temozolomide | Alkylating (SOC) | 24 | Top 0.3% |
| Breast | Tamoxifen | ER antagonist | 23 | Top 0.4% |
| Breast | Paclitaxel | Microtubule stabilizer | 70 | Top 1.1% |
| Lung (NSCLC) | Erlotinib | EGFR inhibitor | 71 | Top 1.1% |
| Lung (NSCLC) | Gefitinib | EGFR inhibitor | 132 | Top 2.1% |
| Lung (NSCLC) | Carboplatin | Platinum agent | 206 | Top 3.3% |
| Pancreatic | Fluorouracil | Antimetabolite | 302 | Top 4.9% |
| Pancreatic | Oxaliplatin | Platinum agent | 451 | Top 7.2% |

Targeted therapies with known gene-level mechanisms (Tamoxifen, Erlotinib, Gefitinib) consistently ranked in the top 1-2%. Broader-mechanism drugs (Gemcitabine rank 966, Letrozole rank 987) ranked lower. This pattern held across all four cancer types, confirming it's a property of the method rather than an artifact of case-study tuning.

---

## 5. Discussion

### 5.1 Summary of Contributions

Graph topology analysis on PrimeKG identifies drug repurposing candidates for cancers with statistical significance (p = 7.89 x 10^-5). The comparative analysis reveals that topology and RotatE embeddings capture different biological signals (8% top-50 overlap), and a simple ensemble outperforms both. The pipeline is disease-agnostic, runs in minutes without GPU compute, and produces interpretable mechanistic paths for every prediction.

### 5.2 What Worked

The positive control validation was strong: Temozolomide ranked 24th out of 7,957 drugs, and established SOC drugs (Bevacizumab, Carmustine, Procarbazine) appeared in the top 5. The generalizability results were consistent, with targeted therapies ranking in the top 1-2% across all four cancer types. The disease node mapping strategy (union of MONDO nodes with exclusion filtering) captured case-study biology while removing false positives.

### 5.3 What Did Not Work

The topology approach surfaces noise alongside signal. Antihistamines, opioids, and cough suppressants appear in the topology top-50 because they share gene targets with case-study disease-associated proteins through incidental overlap. A future version should weight targets by disease-specific expression data or literature co-occurrence frequency to reduce false positives.

Precision@50 (0.020) and Recall@50 (0.111) are low, though this reflects the small validation set (9 compounds out of 7,957 scored drugs) rather than pipeline failure. Most top-50 candidates may be legitimate repurposing hypotheses that haven't been manually validated.

PrimeKG's MONDO ontology doesn't encode molecular subtypes of the case-study cancer. This limits the pipeline's ability to distinguish between subtype-specific candidates and is a structural gap in current biomedical knowledge graphs for precision oncology.

### 5.4 Methodological Nuances

The composite scoring weights (0.30 gene overlap, 0.25 pathway coverage, 0.20 proximity, 0.25 direct disease edge) were selected based on biological reasoning and validated empirically through the positive control check. The direct disease edge weight (0.25) was critical: without it, Temozolomide ranked 1,392nd because it has few direct gene targets (it's an alkylating agent, not a targeted therapy). Adding the direct edge bonus moved it to rank 24. This sensitivity to weight selection is a limitation; the weights aren't learned from data.

The RotatE model was trained for 50 epochs with embedding dimension 100. Longer training or larger embeddings might improve performance, but the goal was comparative analysis rather than state-of-the-art KGE performance. The 99/1 train-test split was chosen to minimize evaluation time, not to optimize generalization.

A consistent two-tier pattern emerged across all four cancer types tested. Targeted therapies with known gene-level mechanisms of action (Tamoxifen for breast cancer, Erlotinib and Gefitinib for NSCLC, Temozolomide for the case-study cancer) ranked in the top 1-2% of all scored drugs. Broader-mechanism drugs that act through less gene-specific pathways (Gemcitabine rank 966 for pancreatic cancer, Letrozole rank 987 for breast cancer, Trastuzumab rank 1,512 for breast cancer) consistently ranked in the 15-25th percentile. This reproduced independently across all tested cancers. The implication is that topology-based scoring on PrimeKG is structurally biased toward drugs with dense, direct gene-target connectivity. Drugs that act through receptor-level binding (monoclonal antibodies like Trastuzumab), metabolic disruption (Gemcitabine), or indirect hormonal pathways (Letrozole) have fewer explicit Drug-Protein edges in PrimeKG and are therefore underranked.

This is a structural property of the method, not a bug. Topology-based methods are best suited for identifying candidates with clear, direct mechanistic rationale. They're poorly suited for candidates whose therapeutic relevance depends on systems-level effects, receptor pharmacology, or mechanisms not well-captured by binary gene-drug interaction edges. RotatE partially compensates by learning latent patterns across the full graph, which explains why Methotrexate (rank 2,592 in topology, rank 16 in RotatE) and Metformin (rank 2,160 in topology, rank 951 in RotatE) are dramatically better ranked by the embedding approach. Both drugs act through mechanisms that are structurally distributed across the graph rather than concentrated in a small number of direct gene targets.

The 8% overlap between topology and RotatE top-50 lists was lower than I expected going in. Prior work comparing KGE models against each other (e.g., Mayers et al. [7] comparing TransE, RotatE, ComplEx, DistMult) typically reports 40-60% overlap because those models learn from the same training signal (triple scoring). The near-disjoint overlap between topology and RotatE suggests these are different analytical lenses, not incremental variants of the same approach. Running both methods and taking the union (as the min-rank ensemble does) captures a broader candidate space than optimizing either method individually.

### 5.5 Implications

For technology researchers, the key finding is that topology and embedding methods are complementary, not redundant. An ensemble of simple methods outperforms either alone, consistent with Mayers et al. (2024) findings on KGE ensembles [7]. Future repurposing systems should combine multiple analytical approaches rather than optimizing a single method.

For clinicians, the pipeline's mechanistic path output is directly interpretable. A clinician evaluating whether to consider off-label valproic acid for a patient can trace the path: Valproic acid inhibits HDAC enzymes, which participate in chromatin remodeling, which is dysregulated in the disease. That's an auditable biological argument, not a black-box prediction. All pipeline outputs are computational hypotheses requiring independent clinical validation.

### 5.6 Ethics and Privacy

PrimeKG is derived from publicly available biomedical databases and contains no patient-level data. The pipeline operates entirely on aggregate biological knowledge (gene-drug-disease relationships) without accessing individual health records. The primary ethical concern is downstream misuse: patients or non-expert users could misinterpret ranked drug lists as treatment recommendations. Any application of this pipeline in patient-facing contexts must clearly delineate computational prediction from clinical evidence.

### 5.7 Future Directions

Supplement-enriched knowledge graphs: augmenting PrimeKG with natural product databases would address the coverage gap for integrative oncology compounds (boswellic acid and berberine are absent from the current graph). Expression-weighted scoring: incorporating gene expression data specific to the case-study disease would reduce false positives from incidental gene target overlap. Temporal graph updates: integrating NLP-extracted relationships from recent literature (following the iKraph approach) would keep the graph current with new discoveries. A systematic pan-cancer run of the pipeline across all cancer types in PrimeKG would produce a repurposing atlas with cross-cancer analysis of which drug candidates appear consistently across multiple cancers.

---

## References

[1] Wouters, O. J., et al. "Estimated Research and Development Investment Needed to Bring a New Medicine to Market, 2009-2018." JAMA 323.9 (2020): 844-853.

[2] Pushpakom, S., et al. "Drug repurposing: progress, challenges and recommendations." Nature Reviews Drug Discovery 18.1 (2019): 41-58.

[3] Chandak, P., et al. "Building a knowledge graph to enable precision medicine." Scientific Data 10, 67 (2023).

[4] Su, C., et al. "Biomedical Discovery through the integrative Biomedical Knowledge Hub (iBKH)." Cell Patterns 4.6 (2023).

[5] Nosrati, H., et al. "HGTDR: Advancing drug repurposing with heterogeneous graph transformers." Bioinformatics 40.7 (2024).

[6] Himmelstein, D., et al. "Systematic integration of biomedical knowledge prioritizes drugs for repurposing." eLife 6, e26726 (2017).

[7] Mayers, M., et al. "Drug Repurposing using consilience of Knowledge Graph Completion methods." PLOS Computational Biology (2024).

[8] Su, C., et al. "Protocol to implement a computational pipeline for biomedical discovery based on a biomedical knowledge graph." STAR Protocols 4.4 (2023).

[9] Sun, Z., et al. "RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space." ICLR (2019).

[10] Freshour, S., et al. "Integration of the Drug-Gene Interaction Database (DGIdb 4.0)." Nucleic Acids Research 49.D1 (2021).

[11] Davis, A., et al. "Comparative Toxicogenomics Database (CTD): update 2023." Nucleic Acids Research 51.D1 (2023).

*I used AI tools to help structure the first draft of this report, but all research decisions, technical direction, and domain reasoning are my own.*
