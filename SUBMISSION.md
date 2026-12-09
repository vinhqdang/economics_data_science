# Submission record

- Manuscript: "From Forecasts to Batteries: Grouped Decision-Focused Model Averaging for Capacity Commitment and Storage Siting on Five Continents"
- Journal: Journal of Management Science and Engineering, special issue "Economics and Management Empowered by Data Science" (deadline 31 October 2026)
- Submitted: 1 October 2026 (Vietnam time), section/category "other Special Issues"
- Submitted version: repository commit 9b5ad05 (anonymous single-file LaTeX package `paper/gdma_storage_siting_manuscript_anonymous_submission.zip`; title page, cover letter, highlights and graphical abstract uploaded separately from `paper/`)
- Funding: none. Generative-AI declaration: code writing support and language polishing only.
- First decision: major revision (see below).

## Major revision (manuscript JMSENG-D-26-00435)

- Decision: major revision, due 6 January 2027.
- Revised manuscript: `paper/gdma_storage_siting_manuscript.tex` (anonymous package `paper/gdma_storage_siting_manuscript_anonymous_submission.zip`, built by `paper/make_submission.py`).
- Point-by-point response: `paper/gdma_storage_siting_response.tex` / `.pdf` (cross-references to the manuscript via xr-hyper; compile the manuscript first).
- Revision cover letter: `paper/gdma_storage_siting_revision_cover_letter.tex` / `.pdf`.
- New results: `results/sim2/` (main, exact, presample and calibrated Monte Carlo designs, 200 replications per cell), `results/smoothing.csv`, `results/runtime.csv`. Tables are rebuilt by `experiments/sim_tables.py`, `experiments/smoothing.py` and `experiments/runtime.py`.
- The empirical application results are unchanged from the submitted version.
- Resubmitted: 9 December 2026 (Vietnam time). Resubmitted version: repository commit 7551157 (anonymous package, response letter, revision cover letter with generative-AI declaration; title page, highlights and graphical abstract unchanged).
- Status: revision under review. Keep the code and results at this commit unchanged until the next decision.
