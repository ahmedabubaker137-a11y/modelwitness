from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modelwitness.auditor import _ProbabilityModel
from modelwitness.cache import prediction_cache


class Pipeline:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, rows):
        self.calls += 1
        p = 1/(1+np.exp(-np.asarray(rows)[:, 0].astype(float)))
        return np.column_stack([1-p, p])


def test_scoped_cache_preserves_exact_predictions_copies_and_input_identity():
    model = _ProbabilityModel(Pipeline())
    auditor = SimpleNamespace(models_={'model':model})
    frame = pd.DataFrame({'x':[.25, .5]})
    with prediction_cache(auditor) as state:
        first = model.predict_proba(frame)
        second = model.predict_proba(frame.copy())
        np.testing.assert_array_equal(first, second)
        first[0, 1] = 100
        assert model.predict_proba(frame)[0, 1] < 1
        different = frame.copy()
        different.iloc[0, 0] = np.nextafter(.25, 1.)
        model.predict_proba(different)
        assert state.hits == 2 and state.misses == 2
        assert model.pipeline.calls == 2
    assert state.entries == {} and state.stored_bytes == 0
    model.predict_proba(frame)
    assert model.pipeline.calls == 3


def test_cache_evicts_within_budget_and_resets_after_exception():
    model = _ProbabilityModel(Pipeline())
    auditor = SimpleNamespace(models_={'model':model})
    with pytest.raises(RuntimeError), prediction_cache(auditor, maximum_bytes=2048) as state:
        for index in range(20):
            model.predict_proba(pd.DataFrame({'x':[index]}))
            assert state.stored_bytes <= 2048 and len(state.entries) <= 1
        raise RuntimeError('Intentional caller failure')
    assert state.entries == {}
    model.predict_proba(pd.DataFrame({'x':[1]}))
    assert model.pipeline.calls == 21
