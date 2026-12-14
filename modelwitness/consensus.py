"""Finite-collection consensus reference baselines, separate from ERE inference.

The sign/relative-magnitude statements follow the consensus formulation in
Laberge et al., JMLR 24(364), 2023. We enumerate the supplied finite collection;
we do not implement their complete-model-class optimization or claim its scope.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import rankdata

REFERENCE = 'https://www.jmlr.org/papers/v24/23-0149.html'


def finite_consensus(attributions: ArrayLike, features: list[str], *,
                     reference_id: str, scale: str = 'P(class=1)') -> dict[str, Any]:
    """Return observed sign consensus, strict partial order, and mean-rank baseline.

    All rows must have the same raw features, output class, attribution method,
    reference and scale. Rows must be selected before inspecting their explanations.
    These descriptive baselines need no model independence assumption.
    """
    values = np.asarray(attributions, dtype=float)
    if (values.ndim != 2 or not 1 <= len(values) <= 1000 or values.shape[1] != len(features)
            or not 1 <= len(features) <= 200 or len(set(features)) != len(features)
            or not np.isfinite(values).all()):
        raise ValueError('Use 1..1000 comparable model rows and 1..200 unique finite features')
    if not reference_id or not scale:
        raise ValueError('Declare the common reference fingerprint and attribution scale')
    signs = np.sign(values)
    consensus = np.all(signs == signs[0], axis=0) & (signs[0] != 0)
    magnitude = abs(values)
    # A strict relation excludes pairs equal in every model. Unanimous weak
    # ordering plus a strict inequality in at least one model is transitive.
    more_important = np.all(magnitude[:, :, None] >= magnitude[:, None, :], axis=0)
    more_important &= np.any(magnitude[:, :, None] > magnitude[:, None, :], axis=0)
    more_important &= consensus[:, None] & consensus[None, :]
    ranks = np.stack([rankdata(-row, method='average') for row in magnitude])
    mean_rank = ranks.mean(axis=0)
    return {'reference':REFERENCE, 'models':len(values), 'features':features,
        'attribution_scale':scale, 'reference_id':reference_id,
        'sign_consensus':{name:int(signs[0, j]) if consensus[j] else None for j, name in enumerate(features)},
        'observed_attribution_range':{name:[float(values[:, j].min()), float(values[:, j].max())]
                                      for j, name in enumerate(features)},
        'strict_partial_order':[[features[i], features[j]] for i, j in zip(*np.nonzero(more_important), strict=True)],
        'mean_rank':dict(zip(features, mean_rank.tolist(), strict=True)),
        'mean_rank_order':[features[int(i)] for i in np.argsort(mean_rank, kind='stable')],
        'mean_attribution':dict(zip(features, values.mean(axis=0).tolist(), strict=True)),
        'scope':'Observed finite-collection sign and magnitude consensus; no confidence bound or complete Rashomon-set guarantee',
        'reproduction_scope':'Finite statement-enumeration reference baseline, not reproduction of the original full-model-class optimizer'}
