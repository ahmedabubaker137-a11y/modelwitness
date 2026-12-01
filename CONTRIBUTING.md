# Contributing

Install `.[web,reports,parquet,dev]`, run `python -m pytest` and `ruff check .`.
Use small changes with a reproducible example. Algorithm changes must state their
estimand, sampling assumptions, error budget and failure conditions. A fixed
ensemble is empirical evidence regardless of its size. Keep final holdouts out of
threshold tuning, and do not change benchmarks to hide unfavorable results.

The default attribution method is grouped probability-scale deletion. Additional
methods must explicitly declare their scale, reference distribution and grouping.
Document optional dependencies and licenses. Never commit private data or model
pickles. Record AI assistance accurately; do not invent authorship or history.
