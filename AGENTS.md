# Development rules

Keep the statistical engine independent of training, web, and report dependencies.
Do not use iid model confidence intervals for the fixed SDK model collection.
New guarantees require an explicit estimand, sampling design, and test.
Keep probability-scale feature definitions and reference data compatible.
Never deserialize uploaded models. Never commit credentials or private data.
Run `python -m pytest` and `ruff check .` before a push.
Benchmarks must save raw results and environment metadata; document failures.
Use actual commit dates and disclose the development contribution accurately.
Check PROJECT_STATUS.md for completed work and remaining acceptance items.
