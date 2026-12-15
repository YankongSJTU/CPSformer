# CPSformer — final manuscript package (15 December 2026)

Paper: *Dissecting Cell-Population Representations in Histopathology: Objective, Host Features, and
Auxiliary Supervision versus Spatial Graph Topology* (Patterns submission).

| Path | Content |
|---|---|
| `manuscript/` | `CPSformer_full_manuscript.docx` (author–year citations), `CPSformer_full_manuscript_cellpress.docx` (Cell Press numbered references), `Patterns_cover_letter.docx`, `Patterns_highlights.docx` (highlights, declaration of interests, data/code availability) and the Markdown sources of all four |
| `*.docx` (top level of the delivery folder only) | Copies of the four Word documents |
| `figures/` | Figure 1 (framework, PNG), Figures 2–5 (PDF + PNG), Figure S1 (dual-host dissection), Figure S2 (clinical dissection of the UNI2 host) |
| `tables/` | Table 1 (paired, density-matched mosaic), Table 2 (clinical benchmarks), `clinical_summary.csv` (every value and CI behind Figure 5 / S2 / Table 2), `clinical_facts.json` (all paired tests quoted in Sections 5.5–5.6, pre-training overlap, cap check) |
| `supplementary/CPSformer_revision_supplementary_v7.xlsx` | Supplementary Data workbook (36 sheets; S0_Guide is the index) |
| `results/stress_tests/` | Datasets 1–8 metrics for all 58 models (TCGA and CPTAC) and the 10,017-row paired test table |
| `results/mosaic/` | Paired mosaic protocol: per-anchor cosines (64,380 rows), per-model statistics, paired comparisons |
| `results/clinical/` | Six clinical benchmarks: survival (DSS/OS, three-way), driver mutation, fusion, 22-way classification, stage concordance, drug response (`drug_clean/`), MSI-H (`msi_clean/`), and the five UNI2 cell-crop libraries (`enh_clinical/`, cap 100; `enh_clinical_fullcells/`, all nuclei) |

Code, weights and the scripts that regenerate every table: https://github.com/YankongSJTU/CPSformer
