# Cover Letter

Dear Editors of *Patterns*,

We are pleased to submit our manuscript, **"Dissecting Cell-Population Representations in Histopathology: Objective, Host Features, and Auxiliary Supervision versus Spatial Graph Topology,"** for consideration as a research article in *Patterns*.

Cell-graph neural networks are widely advocated as the spatial-topology layer missing from permutation-invariant histopathology foundation models. Yet in practice, three distinct sources of performance are routinely conflated when a cell-graph encoder is compared with an image-level foundation model: the spatial graph architecture, the pre-training objective (self-supervised contrastive learning versus auxiliary tumour-type supervision), and the frozen visual host supplying nuclear features. We believe our manuscript offers a rigorous methodological dissection tailored to *Patterns*' focus on data science methodology, reproducible evaluation, and transparent auditing:

1. **A 58-model, dual-host controlled dissection falsifying spatial graph assumptions.** We evaluate CPSformer — a 6.5–6.8M-parameter two-scale GAT–transformer trained on 21,817 TCGA regions over frozen cell-crop embeddings from either a distilled ResNet-18 student or UNI2-h — against matched controls trained identically on the exact same inputs. Across *both* visual hosts, a 3.4M-parameter appearance-only mean-pooling MLP (no coordinates, no graph, no transformer) matches the full graph–transformer on every benchmark (TCGA cross-scale retrieval, external CPTAC retrieval, stain robustness, and paired mosaics; all paired p ≥ 0.32), while all graph-family, scale, and edge-weight variants lie within three-seed training noise.

2. **Causal separation of scale-agnostic contrastive learning (SAC) from auxiliary tumour-type supervision ($\mathcal{L}_{\mathrm{cls}}$).** Using a paired, density-matched 370-anchor mosaic protocol alongside nine stress batteries and within-type pathological stage concordance, we show that **76% of CPSformer-E's density-matched mosaic advantage (+0.181 → +0.044, tying tiled UNI2 at p = 0.90) and 100% of its LUAD/LUSC hard-negative lead (0.711 → 0.444–0.468, below UNI2's 0.602) arise from 22-way TCGA cancer-type supervision ($\mathcal{L}_{\mathrm{cls}}$)** rather than graph structure or self-supervised learning. Conversely, removing SAC ($w_{\mathrm{con}} = 0$) inflates cross-type scores (+0.414 mosaic, 0.821 LUAD/LUSC) while collapsing within-type discriminative margin and destroying within-type pathological stage concordance (p = 0.595).

3. **A clean, architecture-free positive finding under zero labels.** Stripping away both spatial graphs and cancer-type labels ($\delta = 0$) leaves a 3.4M-parameter mean-pooling MLP trained with pure self-supervised SAC on UNI2 cell crops (1.5 GPU-hours) that expands cross-scale positive–negative retrieval margin 9.2-fold over untrained cell-mean pooling (+0.046 → +0.420; full stack +0.440, 72–80% above UNI2's +0.244), achieves the highest external CPTAC cross-scale retrieval in the study (R@1@300 = 0.975 vs UNI2 0.960), removes mosaic density confounding (+0.071 raw, +0.070 matched), and preserves within-type pathological stage structure (p = 0.042).

4. **Six leak-free clinical benchmarks, completed into a 2×2 architecture-by-objective dissection of the UNI2 host, and a transparent methodological audit.** Under patient-level nested cross-validation across 19–22 TCGA cohorts, we score the distilled encoder, four UNI2 cell-crop encoders (full stack and mean-pooling MLP under each objective) and the untrained mean of the same cell crops on identical patients, folds and heads. The graph layers again never beat the mean-pooling MLP (small significant losses on DSS, driver-mutation and drug-response prediction); the host swap that lifts external retrieval from 0.774 to 0.975 leaves every clinical endpoint within noise of the distilled model; the auxiliary type head raises only the 22-way classification that mirrors its training label (0.915 vs 0.845 for UNI2); no trained cell-crop encoder beats the untrained mean of its inputs on drug response or MSI-H (0.618 vs 0.767); and no encoder adds significant incremental value over clinical covariates. The geometric advantage of zero-label SAC is therefore stated as what it is — a geometric advantage. We document four confounds identified and corrected during our own audit — mosaic density confounding, a black-canvas baseline anchor artefact, training-time BatchNorm drift in the frozen distilled student, and patient-fold/epoch leakage in earlier internal clinical runs — and release all code, weights, and evaluation caches, including the UNI2 cell-crop clinical feature libraries for all 22 cohorts, at https://github.com/YankongSJTU/CPSformer.

This manuscript is not under consideration elsewhere, and all authors have approved the submission. We declare no competing interests and look forward to the reviewers' feedback.

Sincerely,

Yan Kong^{1,4} and Hui Lu^{2,3,4,*}

^{1}SJTU-Yale Joint Center for Biostatistics and Data Science, Shanghai Jiao Tong University

^{2}Department of Bioinformatics and Biostatistics, School of Life Sciences and Biotechnology, Shanghai Jiao Tong University

^{3}Shanghai Children's Hospital, School of Medicine, Shanghai Jiao Tong University

^{4}Shanghai-Chongqing Artificial Intelligence Research Institute

^{*}Correspondence: huilu@sjtu.edu.cn
