# Research paper: checklist against "Assignment 3: Research Paper" guidelines (Track C, Empirical)
Checked 20 Nov 2026 against `submission/D3N_research_paper.pdf` (8 pages; Track C range 8-10).

## Submission checklist (guideline Sec. 9)
| # | Item | Status |
|---|---|---|
| 1 | Base paper is a Q1/Q2 **journal** paper from 2025/2026 | **NO: D3 is ICCV 2025 (conference). Ask the instructor whether a conference base paper is accepted** |
| 2 | Names and roll numbers on page 1 and in README | Done for Talha Aslam (24I-8067). Add group members if any |
| 3 | IEEEtran template, unchanged (conference class, as Track C asks) | Done |
| 4 | Abstract: problem, method, numbers (≈230 words) | Done |
| 5 | Introduction ends with gap, novelty, 5 numbered contributions, organisation | Done |
| 6 | Gap-based literature table (13 studies 2021-2026 + this work as last row), gaps G1-G5 named | Done (Table I) |
| 7 | Conceptual model (Fig. 1), research-design flowchart (Fig. 2), case-study diagram (Fig. 11) | Done (TikZ) |
| 8 | Numbered hypotheses H1-H4, model equations (1)-(11) | Done |
| 9 | Base vs. extended table (Table III) + result graphs (Figs. 3-10) | Done |
| 10 | Robustness: nested models table + plot (Table X, Fig. 10), alternative specification (motion strata, Table XI) | Done |
| 11 | Detailed case study (Sec. IX, news-verification triage) | Done |
| 12 | Figures self-made: TikZ + matplotlib, vector PDF in paper, 400-DPI PNG copies in `figures/` | Done |
| 13 | Every figure, table, equation referenced in text | Done (script check: no unreferenced label) |
| 14 | Every reference has DOI or publisher/arXiv link; BibTeX, IEEE style | Done (20 entries, checked online 20 Nov) |
| 15 | Plagiarism + AI report below 15 % | **YOU must run Turnitin. AI-drafted text will score high: rewrite in your own words first** |
| 16 | File names `i22-xxxx_REPORT_SECTION.pdf`, `i22-xxxx_SECTION.zip` | **Rename `submission/*` with your roll number and section** |
| 17 | Analysis runs end to end from README | Done: `run_all.sh`, `a3/run_a3.sh`, `paper_figures.py` (figures regenerated 20 Nov, tables unchanged) |
| 18 | Informed consent (primary data only) | N/A: only public datasets |
| 19 | Contribution statement (CRediT) | Done (single author; add members if any) |

## Track C rules adapted to a machine-learning study
| Guideline item (survey-oriented) | How it is met here |
|---|---|
| Replicate the base model on own data, report next to published | P0: 97.79 ± 0.08 % vs 98.46 % mAP (Fig. 3) |
| Extended model with real novelty | New cue (temporal sensor-noise physics) + fusion, not a re-run |
| Base vs. extended on 2+ samples | GenBuster (P1), VISION + FloreView (P2), re-encoded copies (P3) |
| Reliability / validity / CMB, G*Power | Not applicable to classifiers; replaced by bootstrap CIs, DeLong, McNemar, seeds, device-disjoint splits |
| Sample profile, data screening, configuration table | Tables IV, V; Sec. VI-B |
| Anonymised data + codebook | Per-clip feature/score CSVs + `CODEBOOK.md` (public datasets, no personal data) |
| Questionnaire | N/A (no survey) |

## Other open points
- Overleaf: upload `submission/overleaf_source.zip`, share the view link with the instructor (edit history is checked).
- Acknowledgment declares AI use honestly; keep it, since the guidelines require a declaration.
- The heading of the guidelines says "Business Research Methods"; confirm it is the brief for this course.
