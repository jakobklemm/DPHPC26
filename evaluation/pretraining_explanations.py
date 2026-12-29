"""Reconstruct the final historical predictors using the evaluation's data and split rules."""
import contextlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'active-sampling'))
import simulate_approaches as sim
from ml.active_sampling import seeded
from ml.load import DEFAULT_RESULTS, HW, app_options, canonical, columns, hardware_features, load_table, strip, valid
from ml.models.common import configs
from ml.transfer import training_data, pretraining_history, fit_pretrained

MODELS = {1:'no-hardware-random-forest', 2:'support-vector', 3:'no-hardware'}
APPS = ['llama.cpp','gromacs','milc','warpx']
RESULTS = ROOT/'active-sampling/results'


def load_data():
    tables, histories = {}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        for app in APPS:
            tables[app] = sim.live_builds(load_table([DEFAULT_RESULTS[app]], app, skip_invalid_json=True))
            others = [a for a in APPS[:3] if a != app]
            histories[app] = sim.live_builds(training_data([DEFAULT_RESULTS[a] for a in others],
                                                           app, applications=others))
    return tables, histories


def snapshot(table, expected, keys):
    """Match the archived input, including the later MILC random campaign only where recorded."""
    if sim.data_hash(table,keys)==expected:
        return table
    # The earlier Threadripper CUDA campaign ended at this sweep run (git 4a2a825e0).
    # All later runs here are single measurements, so removing them after aggregation is safe.
    later = ((table.application=='milc') & table.platform.str.contains('1950X') &
             (table.run_id>'20261205T201026367277Z'))
    assert table.loc[later,'runs'].eq(1).all()
    old = table.loc[~later].copy()
    old['relative'] = old.performance/old.groupby(['application','platform']).performance.transform('max')
    if sim.data_hash(old,keys)!=expected:
        raise ValueError(f'Could not reproduce simulation data {expected}. Check the input campaigns.')
    return old


def replay_cases(tables, histories):
    """Use recorded targets and fit IDs, including any missing targets."""
    for i, method in enumerate(sim.APPROACHES, 1):
        for path in sorted((ROOT/'active-sampling/simulations'/method).glob('*/*.zip')):
            with zipfile.ZipFile(path) as archive:
                meta = json.loads(archive.read('metadata.json'))
                sessions = pd.read_csv(archive.open('sessions.csv'))
            app = meta['application']
            table, history = tables[app], histories[app]
            assert meta['approach']==method and not meta['excluded_platforms'] and not meta.get('abstract_flags')
            table = snapshot(table,meta['data_sha256'],['platform',*sorted(c for c in table if c.startswith('cfg.'))])
            if i>1:
                assert sorted(history.application.unique()) == meta['pretrain_applications']
                assert meta['app_properties']==sim.DEFAULT_PROPERTIES.name
                history = snapshot(history,meta['history_sha256'],['application','platform','run_id'])
            selected = sessions[sessions.pretrained==MODELS[i]]
            assert set(selected.seed)==set(range(meta['historical_fits']))
            for (platform,fit), group in selected.groupby(['platform','seed']):
                pool = app_options(table[table.platform==platform]).reset_index(drop=True)
                train = pretraining_history(sim.TRANSFER[method],table,history,app,platform)
                assert len(pool)>meta['budget'] and len(train)
                assert (train.application.eq(app) if i==1 else train.application.ne(app)).all()
                assert (train.platform.eq(platform) if i==2 else train.platform.ne(platform)).all()
                if fit:
                    keys = 'platform' if i==1 else ['application','platform']
                    train = train.groupby(keys,group_keys=False).sample(frac=meta['fit_fraction'],random_state=fit)
                h = {strip(c):pool[c].iloc[0] for c in columns(pool,HW)}
                info = dict(approach=i,app=app,platform=platform,fit=int(fit),source='simulation',
                            share=meta['fit_fraction'] if fit else 1.,hash_match=True,
                            archived_unseen=group.unseen_values.iloc[0])
                yield info,train,h,configs(pool),pool.relative.to_numpy()


def fit_model(info, train):
    i = info['approach']
    def point_model():
        estimator = seeded(MODELS[i],info['fit'] if info['source']=='simulation' else 0)()
        # The primary regressor is fitted before the optional bootstrap loop.
        # The latter only supplies uncertainty, which we do not use here.
        if hasattr(estimator,'ensemble_size'):
            estimator.ensemble_size = 2
        return estimator
    platform = info['platform'] if info['source']=='simulation' else ''
    return fit_pretrained(sim.TRANSFER[sim.APPROACHES[i-1]],point_model,train,info['app'],platform)


def live_groups():
    """Only final pairs from clean evaluation folders and their half-data ablations."""
    local = {1:'smac-forest',2:'no-hardware-interactions',3:'sparse-bayes'}
    groups = {}
    for path in sorted(RESULTS.rglob('session.json')):
        if path.parent.parent.name!='clean' and 'ablation' not in path.parts:
            continue
        s = json.loads(path.read_text())
        if s.get('pretrained') not in MODELS.values():
            continue
        i = next(i for i,name in MODELS.items() if name==s['pretrained'])
        if s['model'] != local[i]:
            continue
        if 'ablation' not in path.parts:
            expected = (s['application'].replace('llama.cpp','llama') if i==1 else f'approach{i}/warpx')
            if path.parent.parent != RESULTS/expected/'clean':
                continue
        assert s.get('transfer','platform')==sim.TRANSFER[sim.APPROACHES[i-1]]
        key = (i,s['application'],s['platform'],s.get('exclude'),s.get('exclude_seed'),
               tuple(s.get('pretrain_apps',[])),tuple(s.get('pretrain_on',[])),s.get('exclude_percent',0))
        groups.setdefault(key,[]).append(path.parent)
    return groups


def live_traces(cases):
    """Match the first successful live build to the first pooled row and retain every session."""
    frames = []
    groups = live_groups()
    assert len(groups) == len(cases)
    for idx, (key, folders) in enumerate(groups.items()):
        info, _, _, builds, _ = cases[idx]
        assert key[:3] == (info['approach'], info['app'], info['platform'])
        first = json.loads((folders[0]/'0001/build.json').read_text())
        assert first['config'] == builds[0] and first['status'] == 'completed'
        for folder in folders:
            data = pd.read_csv(folder/'evaluation.sampling.csv').sort_values('step')
            assert data.step.tolist() == list(range(1,26)) and data.phase.iloc[0] == 'startup'
            assert data.pretrained.eq(MODELS[info['approach']]).all()
            measured = data.attempted_measured_performance.where(data.attempt_status.eq('completed'))
            assert measured.max()>0
            data['pct'] = 100*measured.cummax().ffill()/measured.max()
            frames.append(data.assign(case=idx,session=folder.name))
    return pd.concat(frames,ignore_index=True)


def live_cases():
    """One fit per distinct preparation, pooling successful measured builds across local seeds."""
    for (i,app,platform,exclude,seed,apps,on,pct),folders in live_groups().items():
        kwargs = dict(exclude=exclude,exclude_seed=seed or 0,exclude_percent=pct)
        with contextlib.redirect_stdout(io.StringIO()):
            if i==1:
                train = app_options(load_table([DEFAULT_RESULTS[app]],app,skip_invalid_json=True,**kwargs))
            else:
                train = training_data(None,app,applications=apps,**kwargs)
                if on:
                    train = train[train.platform.map(lambda p:any(x.lower() in p.lower() for x in on))]
        rows = {}
        for folder in folders:
            for path in sorted(folder.glob('*/build.json')):
                b = json.loads(path.read_text())
                if b.get('status')!='completed' or not b.get('performance') or not b.get('config'):
                    continue
                system = path.with_name('system.json')
                if not system.exists():
                    continue
                if not rows:
                    h = hardware_features(json.loads(system.read_text()))
                rows.setdefault(json.dumps(b['config'],sort_keys=True),[]).append(b['performance'])
        assert rows and len(train), folders
        y = np.array([np.mean(v) for v in rows.values()])
        info = dict(approach=i,app=app,platform=platform,fit=seed if pct else 0,
                    share=1-pct/100,source='live',exclude=exclude,match=' '.join(on),sessions=len(folders))
        yield info,train,h,[json.loads(c) for c in rows],y/y.max()


def analyse(case):
    """Score measured candidates, then perturb the first live build or the simulated top build."""
    info,train,h,builds,y = case
    model = fit_model(info,train)
    p = model.predict_performance(h,builds)[0]
    assert np.isfinite(p).all() and (p>0).all() and (y>0).all()
    order = np.argsort(-p)
    anchor = 0 if info['source']=='live' else order[0]
    best = builds[anchor]
    rho = spearmanr(p,y).statistic if np.ptp(p) and np.ptp(y) else np.nan
    summary = dict(**info,train=len(train),pool=len(y),rho=rho,top=y[order[0]],
                   warm=y[order[:2]].max(),ties=int((p==p.max()).sum()),
                   target_in_history=bool(((train.platform==info['platform']) &
                                           (train.application==info['app'])).any()))
    sources = train.groupby(['application','platform']).size().rename('rows').reset_index()
    points = pd.DataFrame(dict(predicted=p,measured=y,rank=order.argsort()+1,config=builds))
    variants, labels = [], []
    app = info['app']
    for flag,old in best.items():
        for new in sorted({b.get(flag,'default') for b in builds if b.get(flag,'default')!=old},key=str):
            other = {**best,flag:new}
            if not valid(other,h,app):
                continue
            left,right = [canonical(app,x,h) for x in (best,other)]
            if [f for f in left if left[f]!=right.get(f)]!=[flag]:
                continue
            variants.append(other)
            labels.append((flag,old,new))
    effects = pd.DataFrame(labels,columns=['flag','reference','alternative'])
    effects['change'] = 100*(model.predict_performance(h,variants)[0]/p[anchor]-1) if variants else []
    return summary,sources,points,effects


def collect(results):
    """Link each output to a single training history without retaining hundreds of estimators."""
    summaries, sources, points, effects = [],[],[],[]
    for idx,(summary,history,pool,contrasts) in enumerate(results):
        summaries.append(dict(case=idx,**summary))
        sources.append(history.assign(case=idx))
        points.append(pool.assign(case=idx))
        effects.append(contrasts.assign(case=idx))
    return (pd.DataFrame(summaries), *(pd.concat(rows,ignore_index=True) for rows in (sources,points,effects)))


def archived_starts():
    """Read only the two pretraining decisions, shared by all downstream samplers."""
    import csv
    rows = []
    for i, method in enumerate(sim.APPROACHES,1):
        for path in sorted((ROOT/'active-sampling/simulations'/method).glob('*/*.zip')):
            with zipfile.ZipFile(path) as archive, archive.open('evaluation.sampling.csv') as stream:
                header = next(csv.reader([next(stream).decode()]))
                marker = (','+MODELS[i]+',').encode()
                for line in stream:
                    if b',startup,' not in line or marker not in line[:240]:
                        continue
                    row = dict(zip(header,next(csv.reader([line.decode()]))))
                    if row['pretrained']==MODELS[i]:
                        rows.append(dict(approach=i,app=row['application'],platform=row['platform'],
                                         fit=int(row['seed']),rank=int(row['step']),
                                         archived=json.dumps(json.loads(row['attempted_build']),sort_keys=True)))
    return pd.DataFrame(rows).drop_duplicates()


def explain_choice(case, contrasts, winner, limit=5):
    """Exact finite Shapley decomposition of a specified build contrast on log predictions."""
    from math import comb
    info,train,h,_,_ = case
    flags, combinations = [],[winner]
    for row in contrasts.sort_values('change',key=abs,ascending=False).itertuples():
        if row.flag in flags or abs(row.change)<1e-10:
            continue
        proposed = [{**c,row.flag:row.alternative} for c in combinations]
        if not all(valid(c,h,info['app']) for c in proposed):
            continue
        flags.append(row.flag)
        combinations.extend(proposed)
        if len(flags)==limit:
            break
    if not flags:
        raise ValueError('No valid single-option comparison with a nonzero prediction change')
    model = fit_model(info,train)
    # A set bit enables the winner's value. Mask 0 is the all-alternatives baseline.
    scores = np.log(model.predict_performance(h,combinations[::-1])[0])
    n = len(flags)
    phi, interactions = [],np.zeros((n,n))
    for j in range(n):
        bit = 1<<j
        others = [s for s in range(1<<n) if not s & bit]
        phi.append(sum((scores[s|bit]-scores[s])/(n*comb(n-1,s.bit_count())) for s in others))
        for k in range(j):
            b = 1<<k
            double = [scores[s|bit|b]-scores[s|bit]-scores[s|b]+scores[s] for s in others if not s & b]
            interactions[j,k] = interactions[k,j] = np.mean(double)
    np.testing.assert_allclose(sum(phi),scores[-1]-scores[0],atol=1e-10)
    detail = pd.DataFrame(dict(flag=flags,baseline=[combinations[-1][f] for f in flags],
                               selected=[winner[f] for f in flags],log_points=100*np.array(phi)))
    return detail,100*interactions,100*np.expm1(scores-scores[0])


def internal_prediction(case, model, tree_index=0):
    """Trace the deployed configuration through a reconstructed estimator's point prediction."""
    from ml.concepts import concepts
    from ml.load import DEFAULT
    info, train, hardware, builds, _ = case
    build = builds[0]
    target = np.log(model.predict_performance(hardware, [build])[0][0])
    approach = info['approach']
    estimator = model
    if approach != 1:
        mapped = concepts(build, model.abstract, hardware)
        build = {**build, **{k:v for k,v in mapped.items() if model.concepts is None or k in model.concepts}}
        hardware = {**hardware, **model.features}
        estimator = model.model
    fitted = estimator.regressor
    if approach == 3:
        frame = pd.DataFrame([{o:build.get(o,DEFAULT) for o in estimator.options}])
        x = estimator._encode(frame)
        assert list(x.columns)==list(fitted.feature_names_in_)
        terms = pd.DataFrame({'feature':x.columns,'coefficient':fitted.coef_,'value':x.iloc[0].to_numpy()})
        terms['term'] = terms.coefficient*terms.value
        np.testing.assert_allclose(fitted.intercept_+terms.term.sum(),target,atol=1e-10)
        return terms, fitted.intercept_, target

    encoder, reg = fitted.encoder, fitted.regressor
    x = encoder.transform(estimator._prediction_frame(hardware,[build]))
    if approach == 2:
        # The wrapper concatenates application groups in sorted order before fitting SVR.
        donors = pd.concat([g for _,g in train.groupby('application')],ignore_index=True)
        encoded_train = encoder.transform(model.training_table(train)[estimator.feature_columns])
        np.testing.assert_allclose(encoded_train[reg.support_],reg.support_vectors_)
        terms = donors.iloc[reg.support_][['application','platform','run_id']].copy()
        terms['similarity'] = np.exp(-reg._gamma*np.square(reg.support_vectors_-x).sum(axis=1))
        terms['weight'] = reg.dual_coef_[0]
        terms['term'] = terms.similarity*terms.weight
        np.testing.assert_allclose(reg.intercept_[0]+terms.term.sum(),target,atol=1e-10)
        return terms,reg.intercept_[0],target

    labels = list(encoder.numeric)+[f"{col.removeprefix('cfg.')} = {v}"
        for col,values in zip(encoder.categorical,encoder.one_hot.categories_) for v in values]
    predictions = np.array([tree.predict(x)[0] for tree in reg.estimators_])
    np.testing.assert_allclose(predictions.mean(),target,atol=1e-10)
    tree = reg.estimators_[tree_index]
    t = tree.tree_
    path, node = [],0
    while t.children_left[node]!=-1:
        f = t.feature[node]
        assert t.threshold[node]==.5 and x[0,f] in (0,1)
        left,right = t.children_left[node],t.children_right[node]
        yes = bool(x[0,f])
        child, sibling = (right,left) if yes else (left,right)
        path.append(dict(node=node,question=labels[f],yes=yes,child=child,sibling=sibling,
                         sibling_leaf=t.children_left[sibling]==-1,count=t.n_node_samples[node]))
        node = child
    assert node==tree.apply(x)[0]
    np.testing.assert_allclose(t.value[node].item(),predictions[tree_index])
    return pd.DataFrame(path), predictions, target
