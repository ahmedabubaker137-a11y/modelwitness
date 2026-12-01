"""Numeric classifier ONNX interchange with explicit integrity and graph allowlists.

No pickle/joblib loading, custom operator registration, external tensor data or
graph control flow is allowed. ONNX parsing uses native libraries and is not an
OS sandbox: only load a reviewed artifact whose digest is explicitly trusted.
"""

import hashlib
import hmac
import json
import warnings
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

_OPERATORS = {
    'ai.onnx.ml': {'Imputer', 'Scaler', 'LinearClassifier', 'TreeEnsembleClassifier',
                   'SVMClassifier', 'Normalizer', 'ArrayFeatureExtractor'},
    '': {'Cast', 'Concat', 'Gather', 'Identity', 'Reshape', 'MatMul', 'Add', 'Sub',
         'Mul', 'Div', 'Log', 'Clip', 'Sigmoid', 'Softmax', 'Exp', 'ReduceSum',
         'ArgMax', 'Equal', 'Where', 'Not', 'Abs', 'Neg', 'Squeeze', 'Unsqueeze',
         'Constant', 'Transpose', 'IsNaN'},
}


def export_onnx(auditor, path, *, model=None):
    """Export a numeric sklearn pipeline, retaining the SDK probability calibrator.

    Numeric preprocessing and supported sklearn converter families are handled.
    Unsupported converters fail explicitly; categorical interchange is not implied.
    """
    if auditor.categorical_:
        raise ValueError('Initial ONNX export supports numerical raw features only')
    from onnx import TensorProto, helper, numpy_helper
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    name = model or auditor.deployed_name_
    fitted = auditor.models_[name]
    pipeline = fitted.pipeline
    numeric = pipeline.named_steps['preprocess'].named_transformers_['numeric']
    if numeric.named_steps['scale'] == 'passthrough':
        # skl2onnx's sklearn-1.9 classifier tag check rejects string pipeline
        # steps. Remove only the identity step from a shallow conversion copy.
        pipeline = copy(pipeline)
        numeric = copy(numeric)
        numeric.steps = [(key, step) for key, step in numeric.steps if key != 'scale']
        preprocess = copy(pipeline.named_steps['preprocess'])
        preprocess.transformers_ = [(key, numeric if key == 'numeric' else transformer, columns)
                                    for key, transformer, columns in preprocess.transformers_]
        pipeline.steps = [(key, preprocess if key == 'preprocess' else step) for key, step in pipeline.steps]
    initial = [(column, FloatTensorType([None, 1])) for column in auditor.feature_names_]
    estimator = fitted.pipeline.named_steps['model']
    graph = convert_sklearn(pipeline, initial_types=initial, target_opset=17,
                            options={id(estimator): {'zipmap': False}})
    probabilities = graph.graph.output[1].name
    prefix = 'mw_calibration_'
    names = {item.name for item in graph.graph.input} | {item.name for item in graph.graph.initializer}
    names.update(value for node in graph.graph.node for value in (*node.input, *node.output))
    while any(value.startswith(prefix) for value in names):
        prefix = 'mw_'+prefix

    def constant(name, value):
        tensor = numpy_helper.from_array(np.asarray(value), name=prefix+name)
        graph.graph.initializer.append(tensor)
        return tensor.name

    output_name = prefix+'probabilities'
    if fitted.calibrator is not None:
        index = constant('class_index', np.array([1], np.int64))
        low = constant('minimum', np.array(1e-6, np.float32))
        high = constant('maximum', np.array(1-1e-6, np.float32))
        one = constant('one', np.array(1., np.float32))
        coefficient = constant('coefficient', np.array(float(fitted.calibrator.coef_[0, 0]), np.float32))
        intercept = constant('intercept', np.array(float(fitted.calibrator.intercept_[0]), np.float32))
        nodes = [helper.make_node('Gather', [probabilities, index], [prefix+'p1'], axis=1),
                 helper.make_node('Clip', [prefix+'p1', low, high], [prefix+'clipped']),
                 helper.make_node('Sub', [one, prefix+'clipped'], [prefix+'p0']),
                 helper.make_node('Div', [prefix+'clipped', prefix+'p0'], [prefix+'odds']),
                 helper.make_node('Log', [prefix+'odds'], [prefix+'logit']),
                 helper.make_node('Mul', [prefix+'logit', coefficient], [prefix+'weighted']),
                 helper.make_node('Add', [prefix+'weighted', intercept], [prefix+'shifted']),
                 helper.make_node('Sigmoid', [prefix+'shifted'], [prefix+'q1']),
                 helper.make_node('Sub', [one, prefix+'q1'], [prefix+'q0']),
                 helper.make_node('Concat', [prefix+'q0', prefix+'q1'], [output_name], axis=1)]
    else:
        nodes = [helper.make_node('Identity', [probabilities], [output_name])]
    graph.graph.node.extend(nodes)
    del graph.graph.output[:]
    graph.graph.output.append(helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [None, 2]))
    metadata = {'format': 'modelwitness-onnx-1', 'features': auditor.feature_names_,
                'classes': auditor.classes_, 'model_name': name,
                'experiment_id': auditor.experiment_id_, 'dataset_sha256': auditor.dataset_sha256_,
                'probability_calibrated': fitted.calibrator is not None,
                'preprocessing': dict(auditor.preprocessing),
                'scope': 'Binary numeric raw-column inference; float32 conversion may change boundary decisions'}
    helper.set_model_props(graph, {'modelwitness': json.dumps(metadata, allow_nan=False)})
    _validate_graph(graph)
    from onnx import checker
    checker.check_model(graph)
    payload = graph.SerializeToString()
    if len(payload) > 16*1024*1024:
        raise ValueError('Export exceeds the 16 MiB import limit')
    path = Path(path)
    if path.suffix.lower() != '.onnx':
        raise ValueError('Use an .onnx path')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(),
            'metadata': metadata, 'bytes': len(payload)}


def _validate_graph(model):
    from onnx import AttributeProto, TensorProto
    if model.functions or model.training_info or model.graph.sparse_initializer or len(model.graph.node) > 5000:
        raise ValueError('Functions, training graphs, sparse tensors and >5000 nodes are forbidden')
    if not 1 <= len(model.graph.input) <= 200 or len(model.graph.output) != 1:
        raise ValueError('Invalid inference graph input/output count')
    for initializer in model.graph.initializer:
        if initializer.data_location == TensorProto.EXTERNAL or initializer.external_data:
            raise ValueError('External tensor data is forbidden')
        if np.prod(initializer.dims, dtype=np.float64) > 2_000_000:
            raise ValueError('Initializer exceeds element budget')
    for node in model.graph.node:
        if node.domain not in _OPERATORS or node.op_type not in _OPERATORS[node.domain]:
            raise ValueError(f'Operator not allowlisted: {node.domain}:{node.op_type}')
        for attribute in node.attribute:
            if attribute.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
                raise ValueError('Nested graphs are forbidden')
            tensors = ([attribute.t] if attribute.type == AttributeProto.TENSOR else list(attribute.tensors))
            for tensor in tensors:
                if tensor.data_location == TensorProto.EXTERNAL or tensor.external_data:
                    raise ValueError('External tensor attributes are forbidden')
                if np.prod(tensor.dims, dtype=np.float64) > 2_000_000:
                    raise ValueError('Tensor attribute exceeds element budget')


class ONNXPredictor:
    def __init__(self, payload, metadata, backend='auto'):
        if backend not in {'auto', 'onnxruntime', 'reference'}:
            raise ValueError('Use auto, onnxruntime or reference inference backend')
        self.metadata = dict(metadata)
        native_error = None
        if backend != 'reference':
            try:
                import onnxruntime as ort
            except ImportError as exc:
                if backend == 'onnxruntime':
                    raise
                native_error = str(exc)
                warnings.warn(f'ONNX Runtime unavailable; using actual ONNX ReferenceEvaluator: {exc}',
                               RuntimeWarning, stacklevel=2)
            else:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False
                self.session = ort.InferenceSession(payload, sess_options=options,
                                                    providers=['CPUExecutionProvider'])
                self.metadata['runtime_backend'] = 'onnxruntime'
        if backend == 'reference' or native_error is not None:
            import onnx
            from onnx.reference import ReferenceEvaluator
            self.session = ReferenceEvaluator(onnx.load_model_from_string(payload))
            self.metadata['runtime_backend'] = 'onnx_reference'
            self.metadata['native_runtime_unavailable'] = native_error
        self.feature_names_ = metadata['features']
        self.classes_ = metadata['classes']

    def predict_proba(self, X):
        X = pd.DataFrame(X)
        if set(X.columns) != set(self.feature_names_) or not 1 <= len(X) <= 1000:
            raise ValueError('Use 1..1000 rows with the declared feature schema')
        inputs = {}
        for column in self.feature_names_:
            values = X[column].to_numpy(dtype=np.float32)
            if np.isinf(values).any():
                raise ValueError('Infinite inputs unsupported')
            inputs[column] = values.reshape(-1, 1)
        probabilities = np.asarray(self.session.run(None, inputs)[0], float)
        if probabilities.shape != (len(X), 2) or not np.isfinite(probabilities).all() or ((probabilities < -1e-6) | (probabilities > 1+1e-6)).any():
            raise ValueError('Imported model returned invalid probabilities')
        if not np.allclose(probabilities.sum(axis=1), 1., atol=1e-5):
            raise ValueError('Imported probabilities must sum to one')
        return probabilities

    def predict(self, X):
        return np.asarray(self.classes_)[(self.predict_proba(X)[:, 1] >= .5).astype(int)]


def load_onnx(path, *, trusted_sha256, backend='auto'):
    """Load only an explicitly reviewed digest and an allowlisted bounded graph.

    The caller obtains the expected digest through a trusted channel; calculating
    a digest from an arbitrary upload does not establish that artifact's trust.
    Use OS-level worker isolation when loading artifacts from other operators.
    """
    path = Path(path)
    if path.suffix.lower() != '.onnx' or not 1 <= path.stat().st_size <= 16*1024*1024:
        raise ValueError('Only .onnx artifacts within 16 MiB are supported')
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not isinstance(trusted_sha256, str) or not hmac.compare_digest(digest, trusted_sha256.lower()):
        raise ValueError('Artifact does not match the explicitly trusted SHA256')
    import onnx
    model = onnx.load_model_from_string(payload)
    _validate_graph(model)
    onnx.checker.check_model(model)
    properties = {item.key: item.value for item in model.metadata_props}
    try:
        metadata = json.loads(properties['modelwitness'])
        features = metadata['features']
        classes = metadata['classes']
        if (metadata['format'] != 'modelwitness-onnx-1' or not isinstance(features, list)
                or len(set(features)) != len(features) or not all(isinstance(f, str) for f in features)
                or not isinstance(classes, list) or len(classes) != 2 or len(set(classes)) != 2
                or not all(isinstance(value, (str, int, float, bool)) for value in classes)):
            raise ValueError('Invalid metadata')
        if features != [item.name for item in model.graph.input]:
            raise ValueError('Metadata feature schema does not match graph inputs')
        for item in model.graph.input:
            tensor = item.type.tensor_type
            dimensions = tensor.shape.dim
            if tensor.elem_type != onnx.TensorProto.FLOAT or len(dimensions) != 2 or dimensions[1].dim_value != 1:
                raise ValueError('Every raw feature needs a float32 [batch,1] graph input')
            if dimensions[0].dim_value > 1000:
                raise ValueError('Static batch shape exceeds import limit')
        output = model.graph.output[0].type.tensor_type
        if output.elem_type != onnx.TensorProto.FLOAT or len(output.shape.dim) != 2 or output.shape.dim[1].dim_value != 2:
            raise ValueError('Graph output must be float32 binary probabilities [batch,2]')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid ModelWitness ONNX metadata/schema') from exc
    return ONNXPredictor(payload, metadata, backend=backend)
