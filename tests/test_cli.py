import json

from modelwitness.cli import main


def test_grid_and_drift_commands_execute(tmp_path):
    grid=tmp_path/'grid.json'
    grid.write_text(json.dumps({'values':[[1,2],[3,4]],'factor_names':['model','input']}))
    output=tmp_path/'result.json'
    main(['decompose','--input',str(grid),'--output',str(output)])
    assert json.loads(output.read_text())['total_variance']>0
    frame=tmp_path/'features.csv'
    frame.write_text('a,b\n1,3\n2,4\n3,5\n4,6\n')
    main(['drift','--reference',str(frame),'--current',str(frame),'--output',str(output)])
    assert not json.loads(output.read_text())['shifted']


def test_cli_training_uses_policy_holdout(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_classification
    X,y=make_classification(n_samples=100,n_features=4,random_state=9)
    path=tmp_path/'demo.csv'
    pd.DataFrame(X,columns=list('abcd')).assign(target=y).to_csv(path,index=False)
    output=tmp_path/'models.json'
    main(['train','--csv',str(path),'--target','target','--families','logistic','--output',str(output)])
    result=json.loads(output.read_text())
    assert 'audit_policy' in result['split_indices']
    assert result['models'][0]['name']=='logistic'
