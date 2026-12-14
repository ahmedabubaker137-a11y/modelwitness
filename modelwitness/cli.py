"""CLI operations for reproducible binary tabular audits and local services."""

import argparse
import getpass
import json
import os
import secrets
import sys
from pathlib import Path


def _write(result, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False, default=str)+'\n', encoding='utf-8')
    print(output)


def _configuration(path):
    if path is None:
        return {}
    if path.stat().st_size > 64*1024:
        raise ValueError('Configuration exceeds64KiB')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):
        raise TypeError('Configuration must be an object')
    return value


def main(argv=None):
    parser=argparse.ArgumentParser(prog='modelwitness',description='Audit binary tabular model explanations')
    parser.add_argument('command',choices=['train','explain','verify','audit','benchmark','report','serve',
        'stress','fairness','drift','counterfactual','sample','calibrate','decompose','monitor','user','dataset','model-import','model-export'])
    for flag in ['csv','output','input','config','state','reference','current','cache']:
        parser.add_argument('--'+flag,type=Path,default=Path('audit.json') if flag=='output' else Path('.modelwitness/public') if flag=='cache' else None)
    parser.add_argument('--target')
    parser.add_argument('--row',type=int,default=0)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--families',help='Comma-separated model factory names')
    parser.add_argument('--optimize',action='store_true')
    parser.add_argument('--confidence',type=float,default=.95)
    parser.add_argument('--tolerance',type=float,default=.02)
    parser.add_argument('--top-k',type=int,default=3)
    parser.add_argument('--perturbations',type=int,default=16)
    parser.add_argument('--reference-rows',type=int,default=8)
    parser.add_argument('--method',choices=['replacement','shap','lime','integrated-gradients','permutation','pdp'],default='replacement')
    parser.add_argument('--feature')
    parser.add_argument('--group')
    parser.add_argument('--draws',type=int,default=100)
    parser.add_argument('--stages',default='30,100')
    parser.add_argument('--severity',type=float,default=.1)
    parser.add_argument('--interventions', help='Comma-separated input,retraining,hyperparameters,reference,method,temporal')
    parser.add_argument('--intervention-repeats', type=int, default=2)
    parser.add_argument('--intervention-cases', type=int, default=8)
    parser.add_argument('--username')
    parser.add_argument('--role',choices=['viewer','auditor','admin'],default='auditor')
    parser.add_argument('--password-stdin',action='store_true')
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--dataset',choices=['breast_cancer','german_credit','adult','credit_default'],default='breast_cancer')
    parser.add_argument('--trusted-sha256',help='Reviewed artifact digest obtained from a trusted channel')
    args=parser.parse_args(argv)
    if args.command=='serve':
        import uvicorn
        if args.state:
            os.environ['MODELWITNESS_STATE']=str(args.state.resolve())
        if not os.getenv('MODELWITNESS_API_KEY') and not os.getenv('MODELWITNESS_ADMIN_PASSWORD'):
            key=secrets.token_urlsafe(32)
            os.environ['MODELWITNESS_API_KEY']=key
            print('Temporary local operator API key: '+key,flush=True)
        uvicorn.run('modelwitness.api:app',host=args.host,port=args.port,workers=1,access_log=False)
        return
    if args.command=='user':
        from .security import AccessControl
        if not args.username:
            parser.error('user requires --username')
        password=sys.stdin.readline(514).rstrip('\r\n') if args.password_stdin else getpass.getpass('New password (12+ characters): ')
        access=AccessControl((args.state or Path(os.getenv('MODELWITNESS_STATE','.modelwitness')))/'registry.sqlite')
        access.initialize()
        user=access.add_user(args.username,password,args.role)
        print(json.dumps({'id':user.id,'username':user.username,'role':user.role}))
        return
    if args.command=='monitor':
        from .monitoring import run_monitor_schedule
        if not args.config:
            parser.error('monitor requires --config monitoring.json')
        _write(run_monitor_schedule(args.config,once=args.once),args.output)
        return
    if args.command=='dataset':
        from .datahub import load_public_dataset
        X,y,metadata=load_public_dataset(args.dataset,args.cache)
        if args.output.suffix=='.csv':
            args.output.parent.mkdir(parents=True,exist_ok=True)
            X.assign(target=y).to_csv(args.output,index=False)
            print(args.output)
        else:
            _write(metadata,args.output)
        return
    if args.command=='report':
        from .reporting import write_report
        if not args.input:
            parser.error('report requires --input audit.json')
        write_report(json.loads(args.input.read_text(encoding='utf-8')),args.output)
        print(args.output)
        return
    if args.command=='benchmark':
        from .benchmark import run_benchmarks
        _write(run_benchmarks(seed=args.seed),args.output)
        return
    if args.command=='drift':
        from .analytics import drift_report
        from .ingestion import load_dataset
        if not args.reference or not args.current:
            parser.error('drift requires --reference reference.csv --current current.csv')
        _write(drift_report(load_dataset(args.reference),load_dataset(args.current)),args.output)
        return
    if args.command=='decompose':
        from .stats import crossed_decomposition
        if not args.input:
            parser.error('decompose requires --input full-grid.json')
        data=json.loads(args.input.read_text(encoding='utf-8'))
        _write(crossed_decomposition(data['values'],data['factor_names']),args.output)
        return
    if args.command=='model-import':
        from .ingestion import load_dataset
        from .model_io import load_onnx
        if not args.input or not args.trusted_sha256 or not args.csv:
            parser.error('model-import requires --input reviewed.onnx --trusted-sha256 DIGEST --csv rows.csv')
        predictor=load_onnx(args.input,trusted_sha256=args.trusted_sha256)
        _write({'probabilities':predictor.predict_proba(load_dataset(args.csv)).tolist(),'metadata':predictor.metadata},args.output)
        return
    from .auditor import ModelAuditor
    from .ingestion import load_dataset
    if args.csv:
        if not args.target:
            parser.error('--csv requires --target')
        data=load_dataset(args.csv)
        X,y=data.drop(columns=[args.target]),data[args.target]
    else:
        from sklearn.datasets import load_breast_cancer
        data=load_breast_cancer(as_frame=True)
        X,y=data.data,data.target
    if not 0 <= args.row < len(X):
        parser.error('--row is outside the dataset')
    auditor=ModelAuditor(random_state=args.seed,model_families=args.families.split(',') if args.families else None,
        optimize=args.optimize,confidence_level=args.confidence,performance_tolerance=args.tolerance,
        top_k=args.top_k,n_perturbations=args.perturbations,n_reference=args.reference_rows).fit(X,y)
    sample=X.iloc[[args.row]]
    config=_configuration(args.config)
    if args.command=='train':
        result={'models':auditor.compare_models(),'split_indices':auditor.split_indices_,'experiment_id':auditor.experiment_id_}
    elif args.command=='model-export':
        print(json.dumps(auditor.save_model(args.output)))
        return
    elif args.command=='explain':
        if args.method=='replacement':
            result=auditor.explain(sample)
        else:
            from .explainers import global_permutation_importance, pdp_ice
            from .tabular_methods import (
                lime_mixed_explain,
                mlp_integrated_gradients,
                shap_mixed_explain,
            )
            predictor=auditor.deployed_model_
            if args.method=='shap':
                result=shap_mixed_explain(predictor,sample,auditor.reference_,seed=args.seed)
            elif args.method=='lime':
                result=lime_mixed_explain(predictor,sample,auditor.reference_,seed=args.seed)
            elif args.method=='integrated-gradients':
                result=mlp_integrated_gradients(auditor,sample,model=auditor.deployed_name_)
            elif args.method=='permutation':
                result=global_permutation_importance(predictor,auditor.X_test_,auditor.y_test_,seed=args.seed)
            else:
                if not args.feature:
                    parser.error('PDP requires --feature')
                result=pdp_ice(predictor,auditor.X_test_,args.feature)
    elif args.command=='verify':
        result=auditor.verify(sample,**config)
    elif args.command=='sample':
        stages=tuple(int(v) for v in args.stages.split(','))
        if not stages or max(stages)>args.draws:
            parser.error('--stages must be predeclared and <= --draws')
        result=auditor.independent_sampler().verify_until(sample,stages=stages)
    elif args.command=='calibrate':
        policy=auditor.calibrate_policy(**config)
        result={'calibration':policy.calibration_,'evaluation':policy.verify(auditor.X_test_.head(5))}
    elif args.command=='stress':
        if args.interventions:
            from .interventions import InterventionPlan
            result=auditor.intervention_test(plan=InterventionPlan(kinds=tuple(args.interventions.split(',')),
                repeats=args.intervention_repeats, max_cases=args.intervention_cases,
                verification_cases=min(4, args.intervention_cases), seed=args.seed+714), severity=args.severity, **config)
        else:
            result=auditor.stress_test(severity=args.severity,**config)
    elif args.command=='counterfactual':
        result=auditor.counterfactual(sample,**config)
    elif args.command=='fairness':
        if not args.group or args.group not in X:
            parser.error('fairness requires --group with an input column')
        indices=auditor.split_indices_['test']
        result=auditor.evaluate_fairness(auditor.X_test_,y.iloc[indices] if hasattr(y,'iloc') else y[indices],X[args.group].iloc[indices])
    else:
        from .reporting import assemble_audit_report
        groups=X[args.group].iloc[auditor.split_indices_['test']] if args.group else None
        result=assemble_audit_report(auditor,groups=groups,max_verifications=4,stress_severity=args.severity)
        result['selected_prediction']=auditor.verify(sample)
    _write(result,args.output)


if __name__=='__main__':
    main()
