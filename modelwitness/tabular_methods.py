"""Grouped categorical masking and differentiable probability-scale attribution.

Category codes are only an internal reversible transport: the predictor always
receives original raw feature values. They are never treated as ordered features.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from .analytics import _probabilities


class _RawDesign:
    def __init__(self, X, reference):
        self.X, self.reference = pd.DataFrame(X).copy(), pd.DataFrame(reference).copy()
        if (self.X.empty or self.reference.empty or list(self.X.columns) != list(self.reference.columns)
                or self.X.columns.duplicated().any() or len(self.X)>50 or len(self.reference)>256
                or self.X.shape[1]>100):
            raise ValueError('Use matching unique raw columns, <=50 queries, <=256 reference rows and <=100 features')
        self.columns = list(self.X.columns)
        self.categories = {}
        for j, column in enumerate(self.columns):
            if pd.api.types.is_numeric_dtype(self.reference[column]) and not pd.api.types.is_bool_dtype(self.reference[column]):
                if not np.isfinite(self.reference[column].to_numpy(float)).all() or not np.isfinite(self.X[column].to_numpy(float)).all():
                    raise ValueError('Numeric optional-method inputs must be complete and finite')
            else:
                levels = pd.unique(pd.concat([self.reference[column], self.X[column]], ignore_index=True))
                self.categories[j] = [None if pd.isna(v) else v for v in levels]

    def encode(self, frame):
        values = np.empty((len(frame),len(self.columns)))
        for j, column in enumerate(self.columns):
            if j in self.categories:
                levels = self.categories[j]
                def code(value, levels=levels):
                    for i, candidate in enumerate(levels):
                        if (pd.isna(value) and candidate is None) or (candidate is not None and not pd.isna(value) and value == candidate):
                            return i
                    raise ValueError('Category outside frozen raw-value mapping')
                values[:,j] = frame[column].map(code)
            else:
                values[:,j] = frame[column].to_numpy(float)
        return values

    def decode(self, values):
        values = np.asarray(values,float)
        if values.ndim != 2 or values.shape[1] != len(self.columns) or not np.isfinite(values).all():
            raise ValueError('Invalid encoded prediction batch')
        data = {}
        for j, column in enumerate(self.columns):
            if j in self.categories:
                codes = values[:,j]
                if not np.equal(codes,np.rint(codes)).all() or (codes<0).any() or (codes>=len(self.categories[j])).any():
                    raise ValueError('Categorical masking requires exact observed category codes')
                data[column] = [np.nan if self.categories[j][int(code)] is None else self.categories[j][int(code)] for code in codes]
            else:
                data[column] = values[:,j]
        return pd.DataFrame(data,columns=self.columns)

    def predictor(self, predict_proba):
        function = predict_proba.predict_proba if hasattr(predict_proba,'predict_proba') else predict_proba
        return lambda values: _probabilities(function,self.decode(values))


def shap_mixed_explain(predict_proba, X, reference, *, max_evals=None, seed=42):
    """One probability-scale Shapley group per raw numeric/categorical column."""
    design = _RawDesign(X,reference)
    minimum = 2*len(design.columns)+1
    budget = 5*minimum if max_evals is None else max_evals
    if not isinstance(budget,int) or not minimum <= budget <= 20000:
        raise ValueError('Invalid SHAP masking evaluation budget')
    import shap
    background = design.encode(design.reference)
    query = design.encode(design.X)
    predict = design.predictor(predict_proba)
    masker = shap.maskers.Independent(background,max_samples=len(background))
    explainer = shap.PermutationExplainer(predict,masker,feature_names=design.columns,seed=seed)
    explanation = explainer(query,max_evals=budget,silent=True)
    return {'method':'shap_raw_grouped','features':design.columns,'scale':'P(class=1)',
            'attributions':np.asarray(explanation.values).tolist(),
            'base_values':np.asarray(explanation.base_values).tolist(),
            'probabilities':predict(query).tolist(),'seed':seed,'max_evals':budget,
            'categorical_features':[design.columns[i] for i in design.categories],
            'ere_compatible':True,
            'comparison_scope':'Identical raw-feature groups, independent masking reference, class and probability scale required',
            'limitations':['Category codes are reversible transport only; no ordinal interpretation',
                           'Marginal masking can break feature dependencies; Shapley attribution is not causal']}


def lime_mixed_explain(predict_proba, X, reference, *, num_samples=1000, seed=42):
    """Native categorical LIME; continuous slopes and category-match coefficients."""
    design = _RawDesign(X,reference)
    if not isinstance(num_samples,int) or not 100 <= num_samples <= 20000:
        raise ValueError('num_samples must be in100..20000')
    from lime.lime_tabular import LimeTabularExplainer
    background,query = design.encode(design.reference),design.encode(design.X)
    predict = design.predictor(predict_proba)
    explainer = LimeTabularExplainer(background,mode='classification',feature_names=design.columns,
        categorical_features=list(design.categories),
        categorical_names={i:[str(v) for v in levels] for i,levels in design.categories.items()},
        discretize_continuous=False,random_state=seed,feature_selection='none')
    def probabilities(values):
        p=predict(values)
        return np.column_stack([1-p,p])
    coefficients,intercepts,scores,local_predictions=[],[],[],[]
    for row in query:
        result=explainer.explain_instance(row,probabilities,labels=(1,),num_features=len(design.columns),num_samples=num_samples)
        values=np.zeros(len(design.columns))
        for feature,coefficient in result.local_exp[1]:
            values[feature]=coefficient
        coefficients.append(values.tolist())
        intercepts.append(float(result.intercept[1]))
        scores.append(float(result.score))
        local_predictions.append(float(np.asarray(result.local_pred).ravel()[0]))
    return {'method':'lime_raw_grouped','features':design.columns,'coefficients':coefficients,
            'intercepts':intercepts,'surrogate_r2':scores,'local_predictions':local_predictions,
            'probabilities':predict(query).tolist(),'seed':seed,'num_samples':num_samples,
            'categorical_features':[design.columns[i] for i in design.categories],
            'scale':'Continuous standardized slopes and categorical current-value-match coefficients',
            'ere_compatible':False,
            'comparison_scope':'LIME coefficients remain distinct from probability-scale additive contributions',
            'limitations':['Numeric neighborhoods can be off-manifold; raw categorical values stay valid',
                           'Do not supply these mixed coefficient types as ERE attributions']}


def integrated_gradients(predict_gradient, X, baseline, *, steps=256):
    """Trapezoidal path integral with explicit numerical completeness residual.

    `predict_gradient` returns (P(class=1), dP/dX) for a matrix of raw numeric rows.
    The baseline, path and prediction scale are part of the explanation contract.
    """
    x,b=np.asarray(X,float),np.asarray(baseline,float)
    if x.ndim==1:
        x=x[None,:]
    if (x.ndim != 2 or b.shape != (x.shape[1],) or not 1 <= len(x) <= 50
            or not 1 <= x.shape[1] <= 200 or not np.isfinite(x).all() or not np.isfinite(b).all()
            or not isinstance(steps,int) or not 8 <= steps <= 4096):
        raise ValueError('Invalid finite numeric design, baseline or integration budget')
    alpha=np.linspace(0,1,steps+1)
    values,residuals,probabilities=[],[],[]
    baseline_probability=None
    for row in x:
        path=b[None,:]+alpha[:,None]*(row-b)[None,:]
        p,g=predict_gradient(path)
        p,g=np.asarray(p,float),np.asarray(g,float)
        if p.shape != (steps+1,) or g.shape != path.shape or not np.isfinite(p).all() or not np.isfinite(g).all() or ((p<0)|(p>1)).any():
            raise ValueError('Gradient provider returned incompatible or invalid values')
        value=(row-b)*((g[:-1]+g[1:])*.5).mean(axis=0)
        values.append(value.tolist())
        residuals.append(float(p[-1]-p[0]-value.sum()))
        probabilities.append(float(p[-1]))
        baseline_probability=float(p[0])
    return {'method':'integrated_gradients','scale':'P(class=1)','attributions':values,
            'probabilities':probabilities,'baseline':b.tolist(),'baseline_probability':baseline_probability,
            'steps':steps,'completeness_residual':residuals,'ere_compatible':True,
            'comparison_scope':'Same numeric raw features, probability gradient, baseline and path',
            'limitations':['Completeness residual measures quadrature error, not causal fidelity',
                           'Straight paths can leave the data manifold; categorical features require another method']}


def mlp_integrated_gradients(auditor, X, *, baseline=None, steps=256, model='mlp'):
    """Analytic backprop through a fitted numeric sklearn MLP and its calibrator."""
    from sklearn.neural_network import MLPClassifier
    frame=auditor._frame(X)
    fitted=auditor.models_[model]
    network=fitted.pipeline.named_steps['model']
    if auditor.categorical_ or not isinstance(network,MLPClassifier) or network.out_activation_!='logistic':
        raise ValueError('Use a fitted binary numeric MLPClassifier')
    if not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError('Gradient paths require complete numerical query rows')
    scaler=fitted.pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
    scale=np.ones(len(auditor.feature_names_)) if scaler=='passthrough' else scaler.scale_
    def provider(rows):
        transformed=fitted.pipeline.named_steps['preprocess'].transform(pd.DataFrame(rows,columns=auditor.feature_names_))
        a=np.asarray(transformed,float)
        activations=[]
        for index,(weight,bias) in enumerate(zip(network.coefs_,network.intercepts_,strict=True)):
            z=a@weight+bias
            if index==len(network.coefs_)-1:
                a=expit(z)
            elif network.activation=='relu':
                a=np.maximum(z,0)
            elif network.activation=='tanh':
                a=np.tanh(z)
            elif network.activation=='logistic':
                a=expit(z)
            elif network.activation=='identity':
                a=z
            else:
                raise ValueError('Unsupported MLP activation')
            activations.append((z,a))
        p=a[:,0]
        gradient=(p*(1-p))[:,None]
        for index in range(len(network.coefs_)-1,-1,-1):
            gradient=gradient@network.coefs_[index].T
            if index:
                z,hidden=activations[index-1]
                derivative=(z>0) if network.activation=='relu' else (1-hidden**2) if network.activation=='tanh' else hidden*(1-hidden) if network.activation=='logistic' else np.ones_like(z)
                gradient=gradient*derivative
        gradient=gradient/scale[None,:]
        if fitted.calibrator is not None:
            q=fitted.calibrator.predict_proba(fitted.logits(p))[:,1]
            chain=np.zeros_like(p)
            active=(p>1e-6)&(p<1-1e-6)
            chain[active]=float(fitted.calibrator.coef_[0,0])*q[active]*(1-q[active])/(p[active]*(1-p[active]))
            gradient=gradient*chain[:,None]
            p=q
        return p,gradient
    baseline=auditor.X_train_.median().to_numpy(float) if baseline is None else baseline
    result=integrated_gradients(provider,frame.to_numpy(float),baseline,steps=steps)
    result['features']=auditor.feature_names_
    result['model']=model
    return result
