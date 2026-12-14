import numpy as np
import pytest

from modelwitness.consensus import finite_consensus


def test_consensus_retains_incomparable_features_and_signed_disagreement():
    result = finite_consensus([[3, 2, -1], [2, 3, 1]], ['a', 'b', 'c'], reference_id='fixed')
    assert result['sign_consensus'] == {'a':1, 'b':1, 'c':None}
    assert result['strict_partial_order'] == []
    assert result['mean_rank']['a'] == result['mean_rank']['b']
    assert 'no confidence bound' in result['scope']


def test_unanimous_strict_order_is_transitive_without_arbitrary_tie_breaks():
    result = finite_consensus([[3, 2, 1, 1], [4, 3, 2, 2]], list('abcd'), reference_id='fixed')
    order = {tuple(pair) for pair in result['strict_partial_order']}
    assert ('a', 'b') in order and ('b', 'c') in order and ('a', 'c') in order
    assert ('c', 'd') not in order and ('d', 'c') not in order
    for i, j in order:
        for k, end in order:
            if k == j:
                assert (i, end) in order


@pytest.mark.parametrize('values', [[], [[np.nan]], [[np.inf]], [[[1]]]])
def test_consensus_rejects_invalid_evidence(values):
    with pytest.raises(ValueError):
        finite_consensus(values, ['x'], reference_id='fixed')
