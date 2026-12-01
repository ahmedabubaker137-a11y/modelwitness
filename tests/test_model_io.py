import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.model_io import export_onnx, load_onnx


@pytest.mark.parametrize('family', ['logistic', 'random_forest', 'extra_trees'])
def test_safe_onnx_roundtrip_preserves_calibrated_probabilities(tmp_path, family):
    pytest.importorskip('skl2onnx')
    X, y = make_classification(n_samples=160, n_features=3, n_informative=2,
                               n_redundant=0, random_state=12)
    X = pd.DataFrame(X, columns=['a', 'b', 'c'])
    X.loc[0, 'a'] = np.nan
    auditor = ModelAuditor(model_families=[family]).fit(X, y)
    path = tmp_path / 'model.onnx'
    exported = export_onnx(auditor, path)
    restored = load_onnx(path, trusted_sha256=exported['sha256'], backend='reference')
    query = auditor.X_test_.head(10).copy()
    query.iloc[0, 0] = np.nan
    np.testing.assert_allclose(restored.predict_proba(query),
                               auditor.deployed_model_.predict_proba(query), atol=2e-5)
    assert restored.classes_ == auditor.classes_
    assert restored.metadata['runtime_backend'] == 'onnx_reference'
    with pytest.raises(ValueError, match='SHA256'):
        load_onnx(path, trusted_sha256='0'*64)


def test_custom_operator_graph_is_rejected_before_runtime(tmp_path):
    pytest.importorskip('onnx')
    from onnx import TensorProto, helper
    X = helper.make_tensor_value_info('a', TensorProto.FLOAT, [None, 1])
    Y = helper.make_tensor_value_info('p', TensorProto.FLOAT, [None, 2])
    graph = helper.make_graph([helper.make_node('UnsafeCustom', ['a'], ['p'], domain='custom')], 'bad', [X], [Y])
    model = helper.make_model(graph)
    path = tmp_path / 'bad.onnx'
    payload = model.SerializeToString()
    path.write_bytes(payload)
    with pytest.raises(ValueError, match='allowlisted'):
        load_onnx(path, trusted_sha256=hashlib.sha256(payload).hexdigest())
