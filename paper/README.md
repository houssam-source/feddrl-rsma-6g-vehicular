# Manuscript

`manuscript.tex` — IEEE conference-format paper: *Search- and Learning-Augmented Inference for
Federated DRL in 6G Vehicular Networks: A Two-Layer Harness over FedDRL-RSMA*.

## Compile

Overleaf (recommended): upload the repository (or sync from GitHub
`houssam-source/feddrl-rsma-6g-vehicular`), set the compiler to pdfLaTeX, main document
`paper/manuscript.tex`. The manuscript inputs generated booktabs tables from
`results/tables/` and can include figures from `results/figures/` (vector PDFs).

Locally: `pdflatex manuscript.tex && pdflatex manuscript.tex` (IEEEtran, booktabs, multirow,
graphicx, amsmath, url — all in TeX Live/MiKTeX default distributions).

## Sections

1. Introduction (motivation, opportunity/pathology/engineering-answer narrative, contributions C1–C6)
2. Related Work (RSMA & vehicular allocation; DRL for RAN; search–learning hybrids; federated RL;
   LLMs for network management; AoI; positioning)
3. Background: the FedDRL-RSMA baseline
4. Problems Found, Formalized (P1–P4; Eqs. 1–4)
5. Proposed Architecture (A* scheduler, dynamic manager, shared belief, learned manager)
6. Methodology (reconstruction & verification; training/evaluation protocol; latency measurement;
   oracle labeling; threats to validity)
7. Results (Tables I–II imported from results/tables/)
8. Where the Harness Wins, Where It Lacks (with fix map)
9. Conclusion

## Citation hygiene — action required before submission

References [11] (`mcts-ran`), [13] (`fedrl-survey`), and [14] (`llm-ran`) are marked
"(representative)": they stand in for well-established research directions whose exact
best-fitting papers the author should select and verify (exact titles, authors, venues, years).
All other references are standard works with accurate venues. Replace the representative entries
and re-run `pdflatex`.
