# Highlights

- 58-model dual-host dissection separates graph topology, objective, and host features
- Spatial graph layers add zero gain over a 3.4M mean-pooling MLP on either host
- Cancer-type loss drives 76% of mosaic and all LUAD/LUSC hard-negative gains
- Pure zero-label SAC lifts margin 9.2× (+0.420) and tops CPTAC retrieval (0.975)
- Geometric gains do not reach clinical endpoints; six leak-free benchmarks released

---

# Declaration of Interests

The authors declare no competing interests.

# Data and Code Availability

- **Code**: https://github.com/YankongSJTU/CPSformer (complete training, evaluation, mosaic-protocol and clinical-benchmark suite; pre-trained weights via linked storage).
- **Data**: All whole-slide images and clinical annotations are publicly available from The Cancer Genome Atlas (TCGA) and the Clinical Proteomic Tumor Analysis Consortium (CPTAC). The constructed evaluation sets (stress tests, mosaic protocol, external validation, UNI2 cell-crop clinical feature libraries) are regenerated from the public slides by the released scripts, and the canonical result tables are provided as Supplementary Data.
- **Any additional information** required to reanalyze the data reported here is available from the lead contact upon request.

# CRediT Author Contributions

**Yan Kong**: Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, Visualization, Writing – original draft. **Hui Lu**: Conceptualization, Supervision, Funding acquisition, Writing – review & editing.
