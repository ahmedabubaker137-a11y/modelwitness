"""Run from an installed checkout: python examples/sdk_demo.py."""

import json

from sklearn.datasets import load_breast_cancer

from modelwitness import ModelAuditor

data = load_breast_cancer(as_frame=True)
auditor = ModelAuditor(random_state=42).fit(data.data, data.target)
result = auditor.verify(auditor.X_test_.head(1))
print(json.dumps(result, indent=2))
