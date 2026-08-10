Directories:
scoring/          CP chain, OOD gate, table generators, config
scoring/results/  already-scored STL data (five channels + fusion, per record)
stl_extension/    STL splits, self-consistency samples, parser, scoring scripts

Environment: Python 3.8, numpy 1.22.3, torch 2.4.1, sentence-transformers 3.2.1

Reproduce (from this directory, no network or API):
python run_stl_review.py             # scored files -> CP + alpha_l + STL table, reconciled
python scoring/ood_gate.py --smoke   # optional: kNN conformal input gate (needs the embedding model)

STL subset for review; full release upon publication.
