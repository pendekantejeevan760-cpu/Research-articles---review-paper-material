# Resting-State EEG in Autism Spectrum Disorder — Review Companion Materials

Companion data, auditable coding sheets, figures, reproduction scripts, and LaTeX/BibTeX sources for:

> **Jeevan Pendekanti and Monica Subashini M** (2026). *Resting-State EEG in Autism Spectrum Disorder: A Full-Text Review of Signal Features, Analytical Modalities, and Clinical Translation.* Vellore Institute of Technology, Vellore, Tamil Nadu, India.

## Repository Contents

| Path | Description |
| --- | --- |
| `manuscript/main_asd_rseeg.pdf` | Compiled 13-page IEEE-format review manuscript (91 references, 86 clickable DOIs). |
| `manuscript/main_asd_rseeg.tex` | Full LaTeX source (`IEEEtran` journal class). |
| `manuscript/references_asd_rseeg.bib` | Brace-protected BibTeX bibliography with verified DOIs. |
| `data/asd_rseeg_45_fulltext.csv` | Master table of all 45 full-text-verified peer-reviewed ASD rs-EEG studies (2019–2026). |
| `data/supplementary_coding_audit_45.csv` | Per-study auditable coding sheet backing all reporting and operational-tier bars in Fig. 4b. |
| `data/pubmed_search_counts.json` | Exact PubMed hit and fetch counts across the 6 core queries (216 hits, 155 fetched). |
| `data/pubmed_candidates_rseeg.csv` | Metadata export of the 107 deduplicated PubMed candidate records (no copyrighted full texts). |
| `figures/fig1–fig4 (.pdf/.png)` | Colorblind- and grayscale-safe publication figures. |
| `scripts/audit_summary.py` | Recomputes every summary statistic, median, cohort count, and Fig. 4 percentage. |
| `scripts/reproduce_figures.py` | Regenerates all four PDF/PNG figure pairs directly from `data/asd_rseeg_45_fulltext.csv`. |

## Three-Tier Operational Audit Rubric (Fig. 4b)

- **Muscle / EMG control (`emg_tier`):** `Dedicated` (separate EMG channels or quantitative high-frequency EMG regression; 0/45), `Routine_ICA_or_Pipeline` (ICLabel, MARA, HAPPE, MADE, or explicit muscle/myogenic artifact rejection; 20/45), `Not_Specified` (25/45).
- **Medication (`med_tier`):** `Controlled_or_Excluded` (exclusion, washout, stable-dose requirement, or medication-naive sensitivity analysis; 20/45), `Reported_Only` (2/45), `Not_Specified` (23/45).
- **ID / Minimally Verbal (`id_mv_tier`):** `Included` (explicitly includes ID/IQ < 70/MV; 6/45), `Excluded` (explicitly excludes ID or restricts to IQ >= 70/Level 1/high-functioning; 13/45), `Not_Specified` (26/45).

## Reproducing Summary Statistics and Figures

```bash
python scripts/audit_summary.py
python scripts/reproduce_figures.py
```

Requires Python 3.9+ with `numpy` and `matplotlib` (for `reproduce_figures.py`).

## Copyright & Contact

No copyrighted publisher PDFs or extracted full texts are redistributed in this repository. Every primary study is indexed by DOI in `data/asd_rseeg_45_fulltext.csv` and `manuscript/references_asd_rseeg.bib`.

Corresponding author: Jeevan Pendekanti (`pendekante.jeevan2023@vitstudent.ac.in`).
