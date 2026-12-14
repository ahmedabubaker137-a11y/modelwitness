import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.reporting import assemble_audit_report


def test_intersectional_coverage_counts_intervals_and_denominators_match_audited_rows():
    values, labels = make_classification(n_samples=160, n_features=4, random_state=14)
    auditor = ModelAuditor(model_families=['logistic'], n_reference=2, n_perturbations=2).fit(
        pd.DataFrame(values, columns=list('abcd')), labels)
    groups = [('A' if i % 2 else 'B', 'X' if i % 3 else 'Y') for i in range(len(auditor.X_test_))]
    result = assemble_audit_report(auditor, groups=groups, max_verifications=12)
    evidence = result['group_explanation_reliability']
    assert sum(row['n_audited'] for row in evidence) == 12
    for row in evidence:
        assert row['small_sample']
        for kind in ('formal', 'empirical'):
            rate = row[kind+'_verification_coverage'] if kind == 'formal' else row['empirical_support_coverage']
            low, high = row[kind+'_coverage_interval']
            assert 0 <= low <= rate <= high <= 1
            assert row[kind+'_coverage_count'] == round(rate*row['n_audited'])
        for feature, interval in row['feature_mean_model_support_interval'].items():
            assert interval[0] <= row['feature_mean_model_support'][feature] <= interval[1]
    coverage = result['fairness']['explanation_coverage']['groups']
    assert sum(group['n'] for group in coverage) == 12
    assert all(np.isfinite(group['verification_coverage']['interval']).all() for group in coverage)
