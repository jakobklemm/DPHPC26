"""Offline replay of live active sampling. Only attempted configurations receive feedback."""
import csv
import gzip
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import pretraining_explanations as P
from ml.active_sampling import LiveActiveSampler, seeded
from ml.load import hardware_features
from ml.models import ResidualCorrection



def sessions():
    groups = list(P.live_groups().items())
    tasks = [(idx, key[0], folders) for idx,(key,folders) in enumerate(groups)]
    for f in sorted(P.RESULTS.glob('**/clean/active-*/session.json')):
        meta = json.loads(f.read_text())
        if meta['pretrained']=='none' and meta['model']=='gaussian-process':
            tasks.append((None,4,[f.parent]))
    return tasks


def records(folder, name):
    with (folder/f'evaluation.{name}.csv').open() as stream:
        return {int(r['step']):r for r in csv.DictReader(stream)}


def details(model, hardware, config, sample_steps):
    """Terms of the current live model for one logged recommendation, on its log scale."""
    local = getattr(model,'correction',model)
    fitted = local.regressor
    if hasattr(local,'option_pairs'):
        frame = pd.DataFrame([{o:config.get(o,'default') for o in local.options}])
        x = local._encode(frame)
        values = x.iloc[0].to_numpy()*fitted.coef_
        terms = dict(zip(x.columns,values))
        intercept = fitted.intercept_
    else:
        frame = local._prediction_frame(hardware,[config])
        if fitted.constant:
            return {}, float(fitted.predict(frame)[0])
        x = fitted.encoder.transform(frame)
        reg = fitted.regressor
        if hasattr(reg,'estimators_'):
            # Decompose each tree into changes in node means on its actual decision path.
            names = list(fitted.encoder.numeric)+[col.removeprefix('cfg.') for col,levels in
                zip(fitted.encoder.categorical,fitted.encoder.one_hot.categories_) for _ in levels]
            terms, intercept = {},0.
            for tree in reg.estimators_:
                t = tree.tree_
                path = tree.decision_path(x).indices
                intercept += t.value[0].item()/len(reg.estimators_)
                for a,b in zip(path,path[1:]):
                    name = names[t.feature[a]]
                    terms[name] = terms.get(name,0.)+(t.value[b]-t.value[a]).item()/len(reg.estimators_)
        elif hasattr(reg,'alpha_') and hasattr(reg,'X_train_'):
            weights = reg.kernel_(x,reg.X_train_)[0]*reg.alpha_*float(np.ravel(reg._y_train_std)[0])
            terms = dict(zip(map(str,sample_steps),weights))
            intercept = float(np.ravel(reg._y_train_mean)[0])
        else:
            encoder = fitted.encoder
            labels = list(encoder.numeric)+list(encoder.one_hot.get_feature_names_out(encoder.categorical))
            terms = dict(zip(labels,x[0]*reg.regressor.coef_*reg.scale_))
            intercept = reg.mean_+reg.regressor.intercept_*reg.scale_
    return {k:float(v) for k,v in terms.items() if abs(v)>1e-14}, float(intercept)


def replay(folder, approach, prior):
    """Replay observations separately so a differing proposal never receives someone else’s result."""
    meta = json.loads((folder/'session.json').read_text())
    h = hardware_features(json.loads((folder/'0001/system.json').read_text()))
    seed, initial = meta['seed'],meta['initial']
    quality = records(folder,'quality')
    sampling = records(folder,'sampling')
    assert list(sampling)==list(range(1,len(sampling)+1)) and len(sampling)<=meta['steps']
    constructor = seeded(meta['model'],seed)
    sampler = LiveActiveSampler(constructor,meta['space'],h,meta['application'],initial=initial,
                                seed=seed,pretrained=None)
    if prior is not None:
        sampler.model_type = partial(ResidualCorrection,prior,constructor,h)
    steps, rows = [],[]
    for step,r in sampling.items():
        build = json.loads(r['attempted_build'])
        row = dict(session=folder.name,approach=approach,app=meta['application'],platform=meta['platform'],
                   seed=seed,share=1-meta.get('exclude_percent',0)/100,step=step,phase=r['phase'],
                   status=r['attempt_status'],before=len(steps),unit=r['performance_unit'])
        if r['attempted_measured_performance']:
            value = float(r['attempted_measured_performance'])
            sampler.tell(build,value)
            steps.append(step)
            row['actual'] = value
        else:
            sampler.fail(build)
        assert len(steps)==int(r['successful_builds'])
        if step in quality:
            q = quality[step]
            rec = json.loads(q['recommended_build'])
            model = sampler.model
            pred = model.predict_performance(h,[rec])[0][0]
            base = prior.predict_performance(h,[rec])[0][0] if prior is not None else 1.
            terms,bias = details(model,h,rec,steps)
            np.testing.assert_allclose(np.log(pred/base),bias+sum(terms.values()),atol=1e-7)
            recorded = float(q['recommended_predicted_value'])
            scale = getattr(model,'performance_scale',float(r['best_observed_performance']))
            checked = np.isclose(pred,recorded,rtol=1e-6,atol=1e-9) and np.isclose(
                pred*scale,float(q['recommended_predicted_performance']),rtol=1e-6,atol=1e-9)
            row.update(recommendation=q['recommended_build'],pred=pred,recorded=recorded,verified=bool(checked),
                       base=base,scale=scale,bias=bias,terms=json.dumps(terms),measured_rec=q['recommended_measured_performance'])
        rows.append(row)
    return rows


def verify_choices(folder, prior):
    """Independently ask the seeded sampler until it requests an unobserved outcome."""
    meta=json.loads((folder/'session.json').read_text())
    hw=hardware_features(json.loads((folder/'0001/system.json').read_text()))
    sampler=LiveActiveSampler(seeded(meta['model'],meta['seed']),meta['space'],hw,meta['application'],
                              initial=meta['initial'],seed=meta['seed'],pretrained=prior)
    trace=[]
    original_rank=sampler.search.rank
    def track(model,builds,count,*,ucb=False):
        ranked=original_rank(model,builds,count,ucb=ucb)
        if ucb:
            _,mean,bonus=ranked[0]
            row.update(winner_mean=float(mean),winner_spread=float(bonus),
                       ucb_gap=float(mean+bonus-ranked[1][1]-ranked[1][2]) if len(ranked)>1 else None)
        return ranked
    sampler.search.rank=track
    for step,r in records(folder,'sampling').items():
        row=dict(session=folder.name,step=step)
        proposed=sampler.ask()
        actual=json.loads(r['attempted_build'])
        row.update(matched=proposed==actual,source=sampler.source)
        trace.append(row)
        if proposed!=actual:
            break
        if r['attempted_measured_performance']:
            sampler.tell(proposed,float(r['attempted_measured_performance']))
        else:
            sampler.fail(proposed)
    return trace


def logged_results():
    """Read the actual live model and independent verification benchmark records."""
    rows=[]
    for _,approach,folders in sessions():
        for folder in folders:
            meta=json.loads((folder/'session.json').read_text())
            sampling=records(folder,'sampling')
            improvement=records(folder,'improvement')
            quality=records(folder,'quality')
            for step,r in sampling.items():
                q=quality.get(step,{})
                actual=r['attempted_measured_performance']
                rows.append(dict(session=folder.name,step=step,approach=approach,app=meta['application'],
                                 platform=meta['platform'],share=1-meta.get('exclude_percent',0)/100,
                                 seed=meta['seed'],build=r['attempted_build'],observed=actual,
                                 best=r['best_observed_performance'],attempt_status=r['attempt_status'],
                                 estimate=q.get('recommended_predicted_performance'),
                                 normalized=q.get('recommended_predicted_value'),
                                 measured=q.get('recommended_measured_performance'),
                                 output=q.get('output_measured_performance'),
                                 pick=q.get('recommended_build'),phase=r['phase'],
                                 rec_status=q.get('prediction_measurement_status'),
                                 changed=improvement.get(step,{}).get('flags_changed_from_first'),
                                 initial_prediction=improvement.get(step,{}).get('first_build_current_prediction')))
    data=pd.DataFrame(rows)
    for col in ['observed','best','normalized','estimate','measured','output','changed','initial_prediction']:
        data[col]=pd.to_numeric(data[col])
    return data


def audit_cohort(meta):
    """Use the common Threadripper CUDA platform and a fixed cold-start control."""
    return ('1950X' in meta['platform'] and 'CUDA' in meta['platform']
            and not meta.get('exclude_percent')
            and (meta['pretrained']!='none' or (meta['application']=='milc' and meta['seed']==0)))


def run_group(task,case,all_choices):
    """Run isolated RNG searches and chronological model refits using only real measurements."""
    idx,approach,folders=task
    with threadpool_limits(1):
        prior=P.fit_model(*case[:2]) if case is not None else None
        rows,choices=[],[]
        for folder in folders:
            rows.extend(replay(folder,approach,prior))
            if all_choices or audit_cohort(json.loads((folder/'session.json').read_text())):
                choices.extend(verify_choices(folder,prior))
        return rows,choices


def rerun(workers=4,all_choices=False):
    """Regenerate the two ledgers. No compilation or hardware benchmarking."""
    import tempfile
    tasks=sessions()
    cases=list(P.live_cases())
    old=os.environ.get('GP_WARNINGS_LOG')
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['GP_WARNINGS_LOG']=str(Path(tmp)/'gp-warnings.log')
            blocks=Parallel(n_jobs=workers,batch_size=1)(
                delayed(run_group)(task,None if task[0] is None else cases[task[0]],all_choices) for task in tasks)
    finally:
        if old is None:
            os.environ.pop('GP_WARNINGS_LOG',None)
        else:
            os.environ['GP_WARNINGS_LOG']=old
    return compact(*([row for block in blocks for row in block[i]] for i in (0,1)))


CACHE=Path(__file__).with_name('live_replay_results.json.gz')


def compact(rows,choices):
    """Keep only training and audit fields. Never expose a divergent proposal as a real choice."""
    keep=('session','step','before','actual','pred','recorded','verified','base','scale','bias',
          'terms','recommendation')
    result=pd.DataFrame([{k:r[k] for k in keep if k in r} for r in rows])
    result.rename(columns={'recommendation':'logged_pick'},inplace=True)
    # Compare against the actual archived physical prediction on every new read.
    result['replay_estimate']=result.pred*result.scale
    result.loc[result.verified.ne(True),['terms','bias','base']]=None
    check=pd.DataFrame(choices)
    check.loc[~check.matched,['winner_mean','winner_spread','ucb_gap']]=np.nan
    return result,check


def log_digest(frame):
    ordered=frame.sort_values(['session','step'])
    return hashlib.sha256(ordered.to_csv(index=False).encode()).hexdigest()


def save_cache(logged,fits,choices):
    data={'digest':log_digest(logged)}
    for key,table in [('fits',fits),('choices',choices)]:
        data[key]=table.astype(object).where(table.notna(),None).to_dict('records')
    with gzip.open(CACHE,'wt',encoding='utf-8') as stream:
        json.dump(data,stream,allow_nan=False,separators=(',',':'))


def read_cache(logged):
    with gzip.open(CACHE,'rt',encoding='utf-8') as stream:
        data=json.load(stream)
    if log_digest(logged)!=data['digest']:
        raise ValueError('Live traces changed. Set rebuild=True to recompute the replay.')
    return pd.DataFrame(data['fits']),pd.DataFrame(data['choices'])
