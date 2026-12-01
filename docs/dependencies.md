# Dependencies and licensing

The core uses NumPy, SciPy, pandas and scikit-learn (BSD-family licenses). FastAPI,
Uvicorn, Next.js and React use permissive licenses; ReportLab and LIME use BSD
licenses and SHAP uses MIT. Dependencies remain separately licensed; this project's
MIT license covers its own source. No vendor source is copied into the repository.

Optional model backends have their own licenses and compatibility requirements.
XGBoost and CatBoost use Apache 2.0; LightGBM and
[InterpretML](https://github.com/interpretml/interpret/blob/develop/LICENSE) use MIT. These optional
factories have all passed the recorded small CPU factory smoke, including
XGBoost, LightGBM, CatBoost, EBM, and MLP; see `benchmarks/model_family_results.json`.
This single configuration is compatibility evidence, not exhaustive version or
hyperparameter validation. Installing an optional group is not itself evidence.

`requirements-lock-py312-windows.txt` records the development environment, including
optional explanation and development tools. It is a reproducibility record for
Python 3.12 on Windows, not a cross-platform hash-locked deployment specification.
The package metadata supplies compatible dependency ranges; package resolvers may
select older compatible versions on Python 3.11. The frontend pnpm lockfile fixes
the tested JavaScript dependency graph. Recheck vulnerabilities after upgrades.

The Python dependency scan covers installed packages available to the advisory
service. It skips unpublished ModelWitness itself. The frontend scan covers
production dependencies. A clean scan does not establish the absence of security
defects in either dependencies or project code.

Known compatibility notes: scikit-learn 1.9 deprecates SVC's probability option for
removal in 1.11; update that factory before widening compatibility beyond 1.10.
Starlette 1.10 emits a deprecation warning for the httpx test client adapter. These
warnings are recorded, not suppressed.

Numeric ONNX exchange optionally uses ONNX and skl2onnx (Apache-2.0) and ONNX
Runtime (MIT). The official reference evaluator executed real graphs when the
native Runtime DLL was unavailable in the recorded Windows environment. Native
runtime acceleration therefore remains environment-dependent. Local password
handling uses argon2-cffi (MIT); credentials and protected source records are not
dependency metadata or repository assets.

Installed NumPy metadata lists BSD-3-Clause, 0BSD, MIT, Zlib, and CC0 components;
its wheel contains separately attributed bundled material. SciPy similarly ships
third-party numerical components. Preserve each distribution's license files
when redistributing binaries. The package's MIT license does not relicense those
dependencies. Check installed license metadata and bundled notices for the exact
build; this overview is not a replacement for those notices.

Public data have their own attribution requirements. The three downloaded UCI
archives are CC BY 4.0, with citations and transformations in
`benchmarks/data_manifest.json`. The bundled Wisconsin source is separately
attributed in BENCHMARKS.md. Raw records are ignored by Git. Give Me Some Credit is
not downloaded or redistributed without reviewing its
[competition rules](https://www.kaggle.com/c/GiveMeSomeCredit/rules). The research
tool could open the official page but could not extract readable rules, so no
license permission is inferred and no copied mirror is used to bypass review.
