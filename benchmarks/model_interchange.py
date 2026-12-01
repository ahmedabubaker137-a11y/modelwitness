"""Verify trusted-digest ONNX round trips with real graph inference."""

import argparse
import json
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor


def run(seed=42):
    X, y = make_classification(n_samples=240, n_features=4, n_informative=2, random_state=seed)
    X = pd.DataFrame(X, columns=['a', 'b', 'c', 'd'])
    native_error = None
    try:
        import onnxruntime
    except ImportError as exc:
        native_error = str(exc)
    else:
        _ = onnxruntime.__version__
    results = []
    with tempfile.TemporaryDirectory(prefix='modelwitness-interchange-') as temporary:
        for family in ['logistic', 'random_forest', 'extra_trees']:
            auditor = ModelAuditor(model_families=[family], random_state=seed).fit(X, y)
            path = Path(temporary) / f'{family}.onnx'
            metadata = auditor.save_model(path)
            restored = auditor.load_model(path, trusted_sha256=metadata['sha256'], backend='reference')
            original = auditor.deployed_model_.predict_proba(auditor.X_test_)
            probabilities = restored.predict_proba(auditor.X_test_)
            error = float(np.max(abs(original-probabilities)))
            if error > 2e-5:
                raise AssertionError(f'{family} round trip error {error} exceeds tolerance')
            results.append({'family': family, 'sha256': metadata['sha256'], 'bytes': metadata['bytes'],
                            'calibration_preserved': metadata['metadata']['probability_calibrated'],
                            'runtime_backend': restored.metadata['runtime_backend'],
                            'heldout_cases': len(auditor.X_test_), 'max_absolute_probability_error': error,
                            'dataset_sha256': auditor.dataset_sha256_, 'experiment_id': auditor.experiment_id_})
    return {'execution_utc': datetime.now(UTC).isoformat(), 'seed': seed,
            'results': results, 'native_onnxruntime_import_error': native_error,
            'versions': {name: version(name) for name in ['numpy', 'scikit-learn', 'onnx', 'skl2onnx', 'onnxruntime']},
            'limitations': ['Numeric raw columns only; categorical interchange not implemented',
                            'Reference evaluator is real ONNX inference but is slower than a native runtime',
                            'Trustlist digest must be obtained through a reviewed channel',
                            'Graph allowlists are not a replacement for OS isolation of third-party artifacts']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('benchmarks/model_io_results.json'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False), encoding='utf-8')
    print(args.output)
