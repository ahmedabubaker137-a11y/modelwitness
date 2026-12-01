import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from modelwitness.tabular_methods import (
    integrated_gradients,
    lime_mixed_explain,
    mlp_integrated_gradients,
    shap_mixed_explain,
)


def mixed_predict(frame):
    p=expit(.5*frame['amount'].to_numpy(float)+frame['category'].map({'A':.6,'B':-.6}).fillna(0).to_numpy())
    return np.column_stack([1-p,p])


def test_mixed_raw_shap_completeness_and_valid_categories():
    pytest.importorskip('shap')
    ref=pd.DataFrame({'amount':np.linspace(-1,1,60),'category':['A','B',None]*20})
    result=shap_mixed_explain(mixed_predict,ref.head(2),ref,max_evals=5)
    np.testing.assert_allclose(np.asarray(result['attributions']).sum(axis=1)+result['base_values'],result['probabilities'],atol=1e-7)
    assert result['categorical_features']==['category']


def test_mixed_lime_keeps_types_and_scope():
    pytest.importorskip('lime')
    ref=pd.DataFrame({'amount':np.linspace(-1,1,60),'category':['A','B',None]*20})
    result=lime_mixed_explain(mixed_predict,ref.head(1),ref,num_samples=500)
    assert result['coefficients'][0][0]>0
    assert not result['ere_compatible'] and 'attributions' not in result


def test_ig_known_gradient_and_invalid_provider():
    def provider(rows):
        p=expit(rows@np.array([.5,-.3]))
        return p,(p*(1-p))[:,None]*[.5,-.3]
    result=integrated_gradients(provider,[[.8,-.2]],[0,0],steps=256)
    assert abs(result['completeness_residual'][0])<1e-6
    with pytest.raises(ValueError):
        integrated_gradients(lambda x:([.5],[[np.nan]]),[[1]],[0])


def test_numeric_mlp_gradient_matches_probability_difference():
    from sklearn.datasets import make_classification

    from modelwitness import ModelAuditor
    X,y=make_classification(n_samples=160,n_features=4,random_state=4)
    a=ModelAuditor(model_families=['mlp'],hyperparameters={'mlp':{'activation':'tanh','max_iter':1500}},random_state=4).fit(pd.DataFrame(X,columns=list('abcd')),y)
    query=a.X_test_.head(2)
    result=mlp_integrated_gradients(a,query,steps=512)
    np.testing.assert_allclose(result['probabilities'],a.models_['mlp'].predict_proba(query)[:,1],atol=1e-9)
    assert max(abs(np.array(result['completeness_residual'])))<1e-4


def test_missing_raw_category_preserves_sdk_prediction():
    pytest.importorskip('shap')
    from sklearn.datasets import make_classification

    from modelwitness import ModelAuditor
    X,y=make_classification(n_samples=140,n_features=3,n_redundant=0,random_state=8)
    frame=pd.DataFrame(X,columns=list('abc'))
    frame['group']=np.where(X[:,0]>0,'A','B').astype(object)
    frame.loc[::7,'group']=np.nan
    a=ModelAuditor(model_families=['logistic']).fit(frame,y)
    query=a.X_test_.head(1).copy()
    query['group']=np.nan
    result=shap_mixed_explain(a.deployed_model_,query,a.reference_,max_evals=9)
    np.testing.assert_allclose(result['probabilities'],a.deployed_model_.predict_proba(query)[:,1],atol=1e-10)
    np.testing.assert_allclose(result['base_values'],a.deployed_model_.predict_proba(a.reference_)[:,1].mean(),atol=1e-10)
