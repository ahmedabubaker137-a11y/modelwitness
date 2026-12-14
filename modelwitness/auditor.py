"""CPU tabular SDK. Model collections are explicitly empirical, never iid by fiat."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .engine import EREConfig, ExplanationReliabilityEngine
from .ingestion import dataset_quality, preprocessing_config


def _metrics(y, probabilities):
    decisions = probabilities >= .5
    return {'accuracy': float(accuracy_score(y, decisions)),
            'auroc': float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
            'precision': float(precision_score(y, decisions, zero_division=0)),
            'recall': float(recall_score(y, decisions, zero_division=0)),
            'f1': float(f1_score(y, decisions, zero_division=0)),
            'brier': float(brier_score_loss(y, probabilities)),
            'log_loss': float(log_loss(y, np.column_stack([1-probabilities, probabilities]), labels=[0, 1]))}


class _ProbabilityModel:
    def __init__(self, pipeline, *, max_dense_cells=10_000_000, encoded_width=None):
        self.pipeline = pipeline
        self.calibrator = None
        self.max_dense_cells = max_dense_cells
        self.encoded_width = encoded_width

    def _raw_probabilities(self, X):
        if self.encoded_width is not None and len(X)*self.encoded_width > self.max_dense_cells:
            raise ValueError('Dense prediction expansion exceeds max_dense_cells; reduce batch/reference size')
        from .cache import cached_prediction
        return cached_prediction(self, X, lambda: self.pipeline.predict_proba(X))

    @staticmethod
    def logits(p):
        p = np.clip(p, 1e-6, 1-1e-6)
        return np.log(p / (1-p)).reshape(-1, 1)

    def calibrate(self, X, y):
        from .cache import invalidate_prediction_cache
        invalidate_prediction_cache(self)
        self.calibrator = LogisticRegression(C=1., max_iter=500).fit(
            self.logits(self._raw_probabilities(X)[:, 1]), y)

    def predict_proba(self, X):
        probabilities = self._raw_probabilities(X)
        if self.calibrator is not None:
            return self.calibrator.predict_proba(self.logits(probabilities[:, 1]))
        return probabilities

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


class ModelAuditor:
    """Fit an empirical comparison set with an independent audit-policy holdout.

    Explanations are raw-feature marginal replacement effects on P(class=1).
    They need not sum to the prediction, and correlated features may create
    off-manifold replacements. Use dependency constraints for local perturbations.
    """

    def __init__(self, confidence_level=.95, performance_tolerance=.02,
                 random_state=42, model_families=None, top_k=3,
                 reliability_threshold=.8, n_reference=8, n_perturbations=16,
                 probability_calibration=True, config=None, optimize=False, hyperparameters=None,
                 policy_fraction=.1, svm_max_train_rows=5000, max_dense_cells=10_000_000,
                 preprocessing=None):
        if not 0 <= performance_tolerance <= 1:
            raise ValueError('performance_tolerance must be in [0,1]')
        if n_reference < 2 or n_perturbations < 1:
            raise ValueError('Need >=2 reference rows and >=1 perturbation')
        self.config = config or EREConfig(confidence_level=confidence_level, top_k=top_k,
                                         reliability_threshold=reliability_threshold)
        self.performance_tolerance = performance_tolerance
        self.random_state = random_state
        self.auto_models = model_families is None
        self.model_families = list(['logistic', 'random_forest', 'extra_trees', 'hist_gradient', 'svm']
                                  if model_families is None else model_families)
        known = {'logistic', 'random_forest', 'extra_trees', 'hist_gradient', 'svm', 'mlp', 'xgboost', 'lightgbm', 'catboost', 'ebm'}
        if (not self.model_families or len(set(self.model_families)) != len(self.model_families)
                or not set(self.model_families).issubset(known)):
            raise ValueError('Choose nonempty unique supported model families')
        self.requested_model_families_ = tuple(self.model_families)
        if (not isinstance(svm_max_train_rows, int) or svm_max_train_rows < 1
                or not isinstance(max_dense_cells, int) or max_dense_cells < 1):
            raise ValueError('Resource budgets must be positive integer counts')
        self.svm_max_train_rows, self.max_dense_cells = svm_max_train_rows, max_dense_cells
        self.n_reference = n_reference
        self.n_perturbations = n_perturbations
        self.probability_calibration = probability_calibration
        self.optimize = optimize
        self.hyperparameters = hyperparameters or {}
        self.preprocessing = preprocessing_config(preprocessing)
        if not 0 < policy_fraction < .3:
            raise ValueError('policy_fraction must be in (0,.3)')
        self.policy_fraction = policy_fraction

    def _estimator(self, family, training_rows=None):
        rows = training_rows if training_rows is not None else (len(self.X_train_) if hasattr(self, 'X_train_') else 0)
        if family == 'svm' and rows > self.svm_max_train_rows:
            raise ValueError('Explicit SVM training exceeds svm_max_train_rows; sample the data or choose a scalable family')
        seed = self.random_state
        choices = {'logistic': lambda: LogisticRegression(C=1., max_iter=1000, random_state=seed),
                   'random_forest': lambda: RandomForestClassifier(n_estimators=60, min_samples_leaf=3, n_jobs=1, random_state=seed),
                   'extra_trees': lambda: ExtraTreesClassifier(n_estimators=60, min_samples_leaf=3, n_jobs=1, random_state=seed),
                   'hist_gradient': lambda: HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15, random_state=seed),
                   'svm': lambda: SVC(C=1., probability=True, random_state=seed),
                   'mlp': lambda: MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=seed)}
        if family in choices:
            return choices[family]()
        if family == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=60, max_depth=3, n_jobs=1, random_state=seed)
        if family == 'lightgbm':
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=60, n_jobs=1, random_state=seed, verbosity=-1)
        if family == 'catboost':
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=60, depth=4, random_seed=seed, verbose=False, thread_count=1)
        if family == 'ebm':
            from interpret.glassbox import ExplainableBoostingClassifier
            return ExplainableBoostingClassifier(random_state=seed, n_jobs=1)
        raise ValueError(f'Unknown model family: {family}')

    def fit(self, X, y):
        X = pd.DataFrame(X).copy().reset_index(drop=True)
        X.columns = X.columns.map(str)
        y = np.asarray(y)
        if X.empty or X.columns.duplicated().any() or len(y) != len(X):
            raise ValueError('Nonempty features with unique names and matching labels required')
        if X.shape[1] > 200 or len(X) > 100_000:
            raise ValueError('SDK limit is 100,000 rows and 200 raw features')
        if pd.isna(y).any() or len(np.unique(y)) != 2:
            raise ValueError('Only binary, nonmissing targets are supported')
        self.classes_ = sorted(np.unique(y).tolist())
        labels = (y == self.classes_[1]).astype(int)
        if np.bincount(labels).min() < 12:
            raise ValueError('At least 12 observations per class are needed for five splits')
        self.feature_names_ = list(X.columns)
        self.numeric_ = X.select_dtypes(include='number').columns.tolist()
        self.categorical_ = [name for name in X if name not in self.numeric_]
        if np.isinf(X[self.numeric_].to_numpy()).any() or any(X[c].nunique() > 100 for c in self.categorical_):
            raise ValueError('Infinite values and categorical cardinality >100 are unsupported')
        if X.isna().all().any():
            raise ValueError('Completely missing features are unsupported')
        # Normalize string columns, keeping true missing values for imputation.
        for name in self.categorical_:
            X[name] = X[name].map(lambda v: str(v) if pd.notna(v) else np.nan)
        indices = np.arange(len(X))
        # The audit-policy holdout is deliberately NOT stratified: finite-grid
        # selective-risk calibration requires iid cases, not fixed class quotas.
        fitting, audit_policy = train_test_split(indices, test_size=self.policy_fraction,
                                                random_state=self.random_state+3)
        development, test = train_test_split(fitting, test_size=.15/(1-self.policy_fraction), stratify=labels[fitting], random_state=self.random_state)
        train, remainder = train_test_split(development, test_size=.35/(.85-self.policy_fraction), stratify=labels[development], random_state=self.random_state+1)
        validation, calibration = train_test_split(remainder, test_size=.15/.35, stratify=labels[remainder], random_state=self.random_state+2)
        self.split_indices_ = {'train': train.tolist(), 'validation': validation.tolist(),
                               'calibration': calibration.tolist(), 'audit_policy': audit_policy.tolist(), 'test': test.tolist()}
        self.splits_ = {name: (X.iloc[idx].copy(), labels[idx]) for name, idx in self.split_indices_.items()}
        self.X_train_, self.y_train_ = self.splits_['train']
        self.X_test_, self.y_test_ = self.splits_['test']
        self.encoded_width_ = len(self.numeric_) + sum(max(1, self.X_train_[name].nunique())
                                                       for name in self.categorical_)
        if self.preprocessing['categorical_imputation'] == 'constant':
            fill = self.preprocessing['categorical_fill_value']
            self.encoded_width_ += int(sum(self.X_train_[name].isna().any() and fill not in self.X_train_[name].dropna().values
                                           for name in self.categorical_))
        dense_cells = max(len(indices) for indices in self.split_indices_.values()) * self.encoded_width_
        self.training_diagnostics_ = {'requested_models': list(self.requested_model_families_),
            'active_models': [], 'skipped_models': [], 'training_rows': len(train),
            'estimated_encoded_features': self.encoded_width_, 'estimated_train_cells': len(train)*self.encoded_width_,
            'largest_partition_dense_cells': dense_cells, 'max_dense_cells': self.max_dense_cells,
            'svm_max_train_rows': self.svm_max_train_rows,
            'scope': 'Conservative float64 dense preprocessing element budget; native model memory is additional'}
        if dense_cells > self.max_dense_cells:
            raise ValueError('Dense one-hot expansion exceeds max_dense_cells before fitting; reduce categories, columns or rows')
        active = list(self.requested_model_families_)
        if 'svm' in active and len(train) > self.svm_max_train_rows:
            if not self.auto_models:
                raise ValueError('Explicit SVM training exceeds svm_max_train_rows; sample the data or choose a scalable family')
            active.remove('svm')
            self.training_diagnostics_['skipped_models'].append({'family': 'svm',
                'reason': 'Training rows exceed the configured quadratic SVM resource cap'})
        self.model_families = active
        self.training_diagnostics_['active_models'] = list(active)
        self.quality_ = dataset_quality(X.iloc[train])
        counts = np.bincount(self.y_train_, minlength=2)
        self.quality_['class_counts'] = {str(label): int(counts[j]) for j, label in enumerate(self.classes_)}
        self.quality_['minority_fraction'] = float(counts.min()/counts.sum())
        if self.quality_['minority_fraction'] < .1:
            self.quality_['warnings'].append('Training target minority fraction is below 0.1; inspect class imbalance')
        self.models_, self.model_results_ = {}, []
        for family in self.model_families:
            numeric = Pipeline([('impute', SimpleImputer(strategy=self.preprocessing['numeric_imputation'])),
                                ('scale', StandardScaler() if self.preprocessing['scale_numeric'] else 'passthrough')])
            categorical = Pipeline([('impute', SimpleImputer(strategy=self.preprocessing['categorical_imputation'],
                fill_value=self.preprocessing['categorical_fill_value'])),
                                    ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
            transforms = []
            if self.numeric_:
                transforms.append(('numeric', numeric, self.numeric_))
            if self.categorical_:
                transforms.append(('categorical', categorical, self.categorical_))
            estimator = self._estimator(family)
            estimator.set_params(**self.hyperparameters.get(family, {}))
            pipeline = Pipeline([('preprocess', ColumnTransformer(transforms)), ('model', estimator)])
            search_grids = {'logistic': {'model__C': [.1, 1., 10.]},
                            'random_forest': {'model__min_samples_leaf': [2, 5]},
                            'extra_trees': {'model__min_samples_leaf': [2, 5]},
                            'hist_gradient': {'model__max_leaf_nodes': [7, 15]},
                            'svm': {'model__C': [.1, 1., 10.]},
                            'mlp': {'model__alpha': [.0001, .01]}}
            cv_result = None
            if self.optimize and family in search_grids:
                folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
                search = GridSearchCV(pipeline, search_grids[family], scoring='neg_log_loss', cv=folds, n_jobs=1)
                search.fit(*self.splits_['train'])
                pipeline = search.best_estimator_
                cv_result = {'best_params': search.best_params_, 'mean_cv_log_loss': float(-search.best_score_)}
            else:
                pipeline.fit(*self.splits_['train'])
            model = _ProbabilityModel(pipeline, max_dense_cells=self.max_dense_cells,
                                      encoded_width=self.encoded_width_)
            if self.probability_calibration:
                model.calibrate(*self.splits_['calibration'])
            self.models_[family] = model
            validation_metrics = _metrics(self.splits_['validation'][1], model.predict_proba(self.splits_['validation'][0])[:, 1])
            self.model_results_.append({'name': family, 'validation': validation_metrics,
                                        'cross_validation': cv_result})
        self.deployed_name_ = max(self.model_results_, key=lambda row: row['validation']['accuracy'])['name']
        best = max(row['validation']['accuracy'] for row in self.model_results_)
        self.eligible_models_ = [row['name'] for row in self.model_results_
                                if row['validation']['accuracy'] >= best-self.performance_tolerance-1e-12]
        for row in self.model_results_:
            row['eligible'] = row['name'] in self.eligible_models_
            row['deployed'] = row['name'] == self.deployed_name_
        self.deployed_model_ = self.models_[self.deployed_name_]
        rng = np.random.default_rng(self.random_state)
        count = min(self.n_reference, len(train)//2)
        reference_indices = rng.permutation(len(train))[:2*count]
        self.reference_ = self.X_train_.iloc[reference_indices[:count]].reset_index(drop=True)
        self.fidelity_reference_ = self.X_train_.iloc[reference_indices[count:]].reset_index(drop=True)
        self.reference_indices_ = [int(train[i]) for i in reference_indices[:count]]
        self.fidelity_reference_indices_ = [int(train[i]) for i in reference_indices[count:]]
        self.bounds_ = {name: (float(self.X_train_[name].min()), float(self.X_train_[name].max())) for name in self.numeric_}
        self.experiment_id_ = uuid4().hex
        self.policy_holdout_consumed_ = False
        self.dataset_sha256_ = hashlib.sha256(X.to_csv(index=False).encode()+labels.tobytes()).hexdigest()
        return self

    def _frame(self, X):
        if not hasattr(self, 'models_'):
            raise ValueError('Call fit before auditing')
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.atleast_2d(X), columns=self.feature_names_)
        if set(X.columns) != set(self.feature_names_):
            raise ValueError('Input columns must exactly match training schema')
        X = X[self.feature_names_].copy().reset_index(drop=True)
        if X.empty or len(X) > 1000 or np.isinf(X[self.numeric_].to_numpy(dtype=float)).any():
            raise ValueError('Use 1..1000 finite rows')
        for name in self.categorical_:
            X[name] = X[name].map(lambda v: str(v) if pd.notna(v) else np.nan)
        return X

    def _attributions(self, model, X, reference=None):
        reference = self.reference_ if reference is None else reference
        base = model.predict_proba(X)[:, 1]
        values = np.zeros((len(X), len(self.feature_names_)))
        for row_index in range(len(X)):
            replacements = pd.concat([X.iloc[[row_index]]] * (len(reference)*len(self.feature_names_)), ignore_index=True)
            for name in self.categorical_:
                replacements[name] = replacements[name].astype(object)
            for j, name in enumerate(self.feature_names_):
                replacements.loc[j*len(reference):(j+1)*len(reference)-1, name] = reference[name].to_numpy()
            values[row_index] = base[row_index] - model.predict_proba(replacements)[:, 1].reshape(len(self.feature_names_), -1).mean(axis=1)
        return values

    def explain(self, X=None, model=None):
        X = self._frame(self.X_train_.head(20) if X is None else X)
        name = model or self.deployed_name_
        values = self._attributions(self.models_[name], X)
        importance = np.abs(values).mean(axis=0)
        return {'method': 'marginal_feature_replacement', 'scale': 'P(class=1)', 'class_1': self.classes_[1],
                'model': name, 'features': self.feature_names_, 'attributions': values.tolist(),
                'global_importance': [{'feature': self.feature_names_[i], 'importance': float(importance[i])}
                                      for i in np.argsort(-importance)],
                'scope': 'global importance averages only the supplied rows',
                'limitations': ['Marginal replacement may be off-manifold and is not causal or additive SHAP']}

    def perturb(self, X, severity=.04, n=None, immutable=(), bounds=None, dependency_validator=None,
                seed=None):
        X = self._frame(X)
        if len(X) != 1 or not 0 <= severity <= 1:
            raise ValueError('Perturb requires one row and severity in [0,1]')
        if not set(immutable).issubset(self.feature_names_):
            raise ValueError('Unknown immutable feature')
        limits = dict(self.bounds_)
        limits.update(bounds or {})
        for name, (low, high) in limits.items():
            if name not in self.numeric_ or not np.isfinite([low, high]).all() or low > high:
                raise ValueError('Bounds must be finite ordered limits for numerical features')
        rng = np.random.default_rng(self.random_state+100 if seed is None else seed)
        count = n or self.n_perturbations
        if not isinstance(count, int) or not 1 <= count <= 10_000:
            raise ValueError('Request 1..10000 perturbation draws')
        donor = self.X_train_.iloc[rng.integers(0, len(self.X_train_), size=count)].reset_index(drop=True)
        result = pd.concat([X]*count, ignore_index=True)
        for name in self.categorical_:
            result[name] = result[name].astype(object)
        weight = rng.uniform(0, severity, count)
        for name in self.feature_names_:
            if name in immutable:
                continue
            if name in self.numeric_:
                original = X[name].iloc[0]
                if pd.isna(original):
                    continue
                proposal = (1-weight)*original+weight*donor[name].fillna(original).to_numpy()
                result[name] = np.clip(proposal, *limits[name])
            else:
                choose = rng.random(count) < severity
                result.loc[choose, name] = donor.loc[choose, name]
        if dependency_validator is not None:
            result = result.loc[result.apply(lambda row: bool(dependency_validator(row)), axis=1)].reset_index(drop=True)
        return result

    def verify(self, X, *, shifted=False, temporal_attributions=None, immutable=(), bounds=None,
               dependency_validator=None, perturbation_severity=.04, categorical=None, dependencies=None, actions=None):
        X = self._frame(X)
        if len(X) > 1:
            return [self.verify(X.iloc[[i]], shifted=shifted, temporal_attributions=temporal_attributions,
                                immutable=immutable, bounds=bounds, dependency_validator=dependency_validator,
                                perturbation_severity=perturbation_severity, categorical=categorical,
                                dependencies=dependencies, actions=actions) for i in range(len(X))]
        if categorical or dependencies or actions:
            from .constraints import feasibility_validator
            declared = feasibility_validator(X, bounds=bounds, categorical=categorical, dependencies=dependencies, actions=actions)
            prior = dependency_validator
            dependency_validator = declared if prior is None else lambda row: declared(row) and prior(row)
        base = self._attributions(self.deployed_model_, X)[0]
        attribution = np.stack([self._attributions(model, X)[0] for model in self.models_.values()])
        probability = float(self.deployed_model_.predict_proba(X)[0, 1])
        decision = probability >= .5
        eligible_agree = np.array([name in self.eligible_models_ and bool(model.predict(X)[0]) == decision
                                   for name, model in self.models_.items()], dtype=bool)
        perturbations = self.perturb(X, severity=perturbation_severity, immutable=immutable,
                                    bounds=bounds, dependency_validator=dependency_validator)
        perturbed_attribution = (self._attributions(self.deployed_model_, perturbations)
                                if len(perturbations) else np.empty((0, len(self.feature_names_))))
        fidelity = self._attributions(self.deployed_model_, X, self.fidelity_reference_)[0]
        result = ExplanationReliabilityEngine(self.config).verify(
            attribution, base, self.feature_names_, decisions=eligible_agree,
            perturbations=perturbed_attribution, fidelity=fidelity, shifted=shifted,
            temporal_attributions=temporal_attributions, inference='empirical')
        result.update({'prediction': self.classes_[int(decision)], 'probability': probability,
                       'positive_class': self.classes_[1], 'deployed_model': self.deployed_name_,
                       'all_attributions': attribution.tolist(), 'model_names': list(self.models_),
                       'eligible_agreeing_mask': eligible_agree.tolist(),
                       'experiment_id': self.experiment_id_, 'dataset_sha256': self.dataset_sha256_,
                       'timestamp': datetime.now(UTC).isoformat(),
                       'fidelity_reference': 'disjoint training reference rows; operational signed deletion diagnostic',
                       'perturbation_scope': 'donor interpolation with observed ranges; dependencies require a caller validator'})
        return result

    def compare_models(self):
        if not hasattr(self, 'models_'):
            raise ValueError('Call fit before comparison')
        return self.model_results_

    def evaluate(self, X=None, y=None):
        if X is None:
            if not hasattr(self, 'X_test_'):
                raise ValueError('Call fit before evaluation')
            X, y = self.X_test_, self.y_test_
        else:
            if y is None:
                raise ValueError('Labels required for evaluation')
            X = self._frame(X)
            unknown = set(np.unique(y)) - set(self.classes_)
            if unknown:
                raise ValueError('Evaluation contains unseen target classes')
            y = (np.asarray(y) == self.classes_[1]).astype(int)
        return {name: _metrics(y, model.predict_proba(X)[:, 1]) for name, model in self.models_.items()}

    def evaluate_fairness(self, X, y, groups, coverage=None, **kwargs):
        from .analytics import fairness_report
        X = self._frame(X)
        if pd.isna(y).any() or set(np.unique(y)) - set(self.classes_):
            raise ValueError('Fairness evaluation contains missing or unseen target classes')
        y = (np.asarray(y) == self.classes_[1]).astype(int)
        return fairness_report(y, self.deployed_model_.predict(X), groups, coverage=coverage, **kwargs)

    def detect_drift(self, X, **kwargs):
        from .analytics import drift_report
        return drift_report(self.X_train_, self._frame(X), **kwargs)

    def counterfactual(self, X, **kwargs):
        from .analytics import counterfactual_search
        X = self._frame(X)
        if len(X) != 1:
            raise ValueError('Counterfactual search requires one row')
        return counterfactual_search(self.deployed_model_.predict_proba, X, self.X_train_.dropna(),
                                     comparison_predictors=[self.models_[name].predict_proba for name in self.eligible_models_],
                                     **kwargs)

    def stress_test(self, X=None, y=None, severity=.1, *, immutable=(), bounds=None,
                    categorical=None, dependencies=None, actions=None, max_verifications=1,
                    max_explanations=20):
        from .analytics import stress_scenarios
        if not isinstance(max_verifications, int) or not 0 <= max_verifications <= 20 or not 1 <= max_explanations <= 100:
            raise ValueError('Use 0..20 verification cases and 1..100 explanation cases')
        if X is None and y is None:
            y = np.asarray(self.classes_)[self.y_test_]
        X = self._frame(self.X_test_ if X is None else X)
        scenarios = stress_scenarios(X, severity=severity, seed=self.random_state,
                                     immutable=immutable, bounds=bounds,
                                     categorical=categorical, dependencies=dependencies, actions=actions)
        labels = None
        if y is not None:
            if pd.isna(y).any() or set(np.unique(y)) - set(self.classes_) or len(y) != len(X):
                raise ValueError('Stress evaluation requires matching known target labels')
            labels = (np.asarray(y) == self.classes_[1]).astype(int)
        explain_count = min(len(X), max_explanations)
        verify_count = min(len(X), max_verifications)
        before = self._attributions(self.deployed_model_, X.head(explain_count))
        probabilities_before = self.deployed_model_.predict_proba(X)[:, 1]

        def verification_coverage(frame):
            if not verify_count:
                return None
            audits = [self.verify(frame.iloc[[i]], immutable=immutable, bounds=bounds,
                categorical=categorical, dependencies=dependencies, actions=actions) for i in range(verify_count)]
            return float(np.mean([bool(audit['empirically_supported_reasons']) for audit in audits]))

        baseline = {'mean_probability': float(probabilities_before.mean()),
                     'mean_confidence': float(np.maximum(probabilities_before, 1-probabilities_before).mean()),
                     'feature_importance': dict(zip(self.feature_names_, np.abs(before).mean(axis=0).tolist(), strict=True)),
                     'empirical_support_coverage': verification_coverage(X)}
        if labels is not None:
            baseline['performance'] = _metrics(labels, probabilities_before)
        result = {}
        for name, frame in scenarios.items():
            probabilities = self.deployed_model_.predict_proba(frame)[:, 1]
            after = self._attributions(self.deployed_model_, frame.head(explain_count))
            correlations, top_support = [], []
            for original, changed in zip(before, after, strict=True):
                original_rank, changed_rank = rankdata(abs(original)), rankdata(abs(changed))
                correlation = (float(np.corrcoef(original_rank, changed_rank)[0, 1])
                               if np.std(original_rank) and np.std(changed_rank) else 0.)
                correlations.append(correlation)
                top = np.argsort(-abs(original), kind='stable')[:self.config.top_k]
                changed_top = set(np.argsort(-abs(changed), kind='stable')[:self.config.top_k])
                top_support.append(float(np.mean([j in changed_top and original[j]*changed[j] > 0 for j in top])))
            result[name] = {'mean_probability': float(probabilities.mean()),
                            'mean_confidence': float(np.maximum(probabilities, 1-probabilities).mean()),
                            'decision_change_rate': float(np.mean((probabilities >= .5) != (probabilities_before >= .5))),
                            'mean_magnitude_rank_correlation': float(np.mean(correlations)),
                            'signed_top_k_retention': float(np.mean(top_support)),
                            'feature_importance': dict(zip(self.feature_names_, np.abs(after).mean(axis=0).tolist(), strict=True)),
                            'empirical_support_coverage': verification_coverage(frame)}
            if labels is not None:
                result[name]['performance'] = _metrics(labels, probabilities)
        return {'severity': severity, 'baseline': baseline, 'scenarios': result,
                'explanation_cases': explain_count, 'verification_cases': verify_count,
                'scope': 'Deliberate bounded stress diagnostics; empirical support coverage only, no formal shift validity or causal realism guarantee'}

    def intervention_test(self, X=None, y=None, **kwargs):
        from .interventions import run_interventions
        return run_interventions(self, X, y, **kwargs)

    def generate_report(self, path, X=None, **kwargs):
        from .reporting import assemble_audit_report, write_report
        return write_report(assemble_audit_report(self, X=X, **kwargs), Path(path))

    def save_model(self, path, *, model=None):
        from .model_io import export_onnx
        return export_onnx(self, path, model=model)

    @staticmethod
    def load_model(path, *, trusted_sha256, backend='auto'):
        from .model_io import load_onnx
        return load_onnx(path, trusted_sha256=trusted_sha256, backend=backend)

    def independent_sampler(self, proposal=None):
        from .sampling import IndependentModelSampler
        return IndependentModelSampler(self, proposal=proposal)

    def calibrate_policy(self, **kwargs):
        from .policies import AuditRiskPolicy
        return AuditRiskPolicy(**kwargs).fit(self)

    def verify_temporal(self, X, snapshots, **kwargs):
        from .longitudinal import verify_temporal
        return verify_temporal(self, X, snapshots, **kwargs)
