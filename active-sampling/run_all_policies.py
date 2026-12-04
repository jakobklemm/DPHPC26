#!/usr/bin/env python3
"""Replay every cold and historical/local policy on the benchmark pools of one application.

llama.cpp by default; --app gromacs/warpx/milc for the others.
--transfer application: the historical models are fitted on the other applications measured on the
target platform instead of the same application on the other platforms (ml/transfer.py).
--transfer nothing-fixed: the historical models are fitted on other applications on other platforms.

Portable version of the temporary dphpc_fullgrid.py experiment runner.
Run from the repository root. See replay_experiments.md for commands.
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from ml.active_sampling import _session
from ml.evaluation_trace import save_tables
from ml.load import DEFAULT_RESULTS, HW, app_options, columns, load_table, strip
from ml.models import MODEL_TYPES
from ml.models.common import configs
from ml.transfer import (ABSTRACT_FLAGS_VARIABLE, CROSS_APPLICATION_TRANSFERS, DEFAULT_PROPERTIES,
                         DEFAULT_TRANSFER, NOTHING_FIXED, TRANSFERS, cross_application_history,
                         cross_application_model, training_data)


class FrozenPoolPredictions:
    """Reuse fixed historical predictions without refitting during a session."""

    def __init__(self, source, pool):
        builds = configs(pool)
        hardware = {strip(c): pool[c].iloc[0] for c in columns(pool, HW)}
        means, spreads = source.predict_performance(hardware, builds)
        self.options = tuple(builds[0])
        self.values = {
            self.key(build): (mean, spread)
            for build, mean, spread in zip(builds, means, spreads)
        }

    def key(self, build):
        return tuple(build[option] for option in self.options)

    def predict_performance(self, hardware, builds):
        return np.asarray([self.values[self.key(build)] for build in builds]).T


def is_gpu(platforms):
    """GPU platforms are named "<CPU> + <GPU> device" (ml.load.platform_name), CPU-only ones by the CPU alone."""
    return platforms.str.contains(' + ', regex=False)


def fit_prior(source_name, training, pool, fit, fraction, compact, transfer=None, *, transfer_mode='application'):
    """Fit one historical model on the training platforms and freeze its predictions for the target pool.

    Fit 0 with fraction 1 is the single fit of earlier runs. Repeated fits (--historical-fits) use
    seed `fit` and, with fraction < 1, a random share of every training platform's builds, so that
    deterministic models (ridge, hardware, ...) vary as well.
    transfer: None, or (target application, properties folder) for transfer across applications,
    where the share is drawn per application and platform.
    """
    if compact:
        from compact_bayes import activate
        activate()
    groups = 'platform' if transfer is None else ['application', 'platform']
    if fraction < 1:
        training = training.groupby(groups, group_keys=False).sample(frac=fraction, random_state=fit)
    model_type = MODEL_TYPES[source_name]
    seeded = fit != 0 and 'random_state' in inspect.signature(model_type.__init__).parameters
    if transfer is not None:
        application, properties = transfer
        platform = pool.platform.iloc[0] if transfer_mode == NOTHING_FIXED else None
        constructor = partial(model_type, random_state=fit) if seeded else model_type
        model = cross_application_model(transfer_mode, constructor, application, platform, properties).fit(training)
        return source_name, fit, FrozenPoolPredictions(model, pool)
    model = model_type(random_state=fit) if seeded else model_type()
    return source_name, fit, FrozenPoolPredictions(model.fit(app_options(training)), pool)


def gpu_compiler_filter(table, compiler, label=''):
    """On CUDA platforms keep only builds whose GPU code `compiler` built, per application.

    Applications that do not record a GPU compiler (MILC) are kept as they are.
    """
    kept = []
    for app, runs in table.groupby('application'):
        recorded = 'cfg.gpu_compiler' in runs and (runs['cfg.gpu_compiler'] != 'default').any()
        if recorded:
            gpu = runs.platform.str.contains('+ CUDA device', regex=False)
            dropped = gpu & (runs['cfg.gpu_compiler'] != compiler)
            for platform, count in runs[dropped].platform.value_counts().sort_index().items():
                print(f'{label}{app} / {platform}: {count} builds without --gpu-compiler {compiler} left out',
                      flush=True)
            runs = runs[~dropped]
        kept.append(runs)
    return pd.concat(kept)


def run_case(local, pool, source, source_name, steps, initial, seed, compact):
    if compact:
        from compact_bayes import activate
        activate()
    result = _session(local, pool, steps, initial, seed, source, evaluation=True)
    for step in range(1, initial + 1):
        del result[f'best@{step}']
    # Only llama.cpp records a workload (pp/tg phases); the other applications have a fixed one.
    workload = pool.workload.iloc[0] if 'workload' in pool else ''
    return dict(result, platform=pool.platform.iloc[0],
                pretrained=source_name, application=pool.application.iloc[0], workload=workload)


def git_state():
    """Commit of the repository and its uncommitted changes (None outside a Git checkout)."""
    def git(*arguments):
        result = subprocess.run(['git', '-C', str(ROOT), *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    commit = git('rev-parse', 'HEAD')
    changes = git('status', '--porcelain', '--untracked-files=no')
    return {'commit': commit, 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'uncommitted_changes': changes.splitlines() if changes else []}


def record_run(path, metadata):
    """Append one entry per start (fresh or resumed), so every result row has a known code version."""
    runs = json.loads(path.read_text()) if path.exists() else []
    runs.append({'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 'git': git_state(), 'data_sha256': metadata['data_sha256'],
                 'command': [sys.executable, *sys.argv]})
    path.write_text(json.dumps(runs, indent=2) + '\n')


def sanitized_paths(paths, temporary):
    """Exclude macOS ZIP metadata and malformed benchmark JSON, as in the run."""
    cleaned = []
    for index, name in enumerate(paths):
        path = Path(name)
        if path.suffix.lower() != '.zip':
            cleaned.append(path)
            continue
        target = Path(temporary) / f'{index}.zip'
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(target, 'w') as output:
            for entry in source.infolist():
                if entry.filename.startswith('__MACOSX/'):
                    continue
                data = source.read(entry)
                if entry.filename.endswith('/benchmark.json'):
                    try:
                        json.loads(data)
                    except (ValueError, UnicodeDecodeError):
                        print(f'Excluded malformed benchmark: {path}/{entry.filename}', flush=True)
                        continue
                output.writestr(entry, data)
        cleaned.append(target)
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app', default='llama.cpp', choices=sorted(DEFAULT_RESULTS),
                        help='application to replay (default: llama.cpp)')
    parser.add_argument('--data', nargs='+', help="result folders/ZIPs; default: the application's results folder")
    parser.add_argument('--output', type=Path,
                        help='default: active-sampling/<app>-all-policies-replay.csv')
    parser.add_argument('--exclude-platform', nargs='+', default=[], metavar='PLATFORM',
                        help='platform names (exact) left out entirely: neither target nor training data')
    parser.add_argument('--gpu-compiler', choices=['clang'],
                        help='on CUDA platforms keep only builds whose GPU code this compiler built '
                             '(nvcc builds pass the flags to the CPU code only); CPU platforms are kept')
    parser.add_argument('--train-on', choices=['all', 'gpu'], default='all',
                        help='platforms the historical models are fitted on, always without the target: '
                             'all (default) or only GPU platforms ("<CPU> + <GPU> device"); '
                             'every platform stays a target')
    parser.add_argument('--transfer', choices=TRANSFERS, default=DEFAULT_TRANSFER,
                        help='history of the historical models: platform = the same application on the other '
                             'platforms (default); application = the other applications measured on the target '
                             'platform; nothing-fixed = other applications on other platforms')
    parser.add_argument('--pretrain-data', nargs='+',
                        help='result folders/ZIPs of the other applications for application or nothing-fixed transfer; '
                             'default: their results folders')
    parser.add_argument('--pretrain-apps', nargs='+', choices=sorted(DEFAULT_RESULTS),
                        help='only these training applications (default: all but --app)')
    parser.add_argument('--app-properties',
                        help='folder with one properties JSON per application '
                             '(default: properties/GPT_6.2_Medium)')
    parser.add_argument('--abstract-flags', metavar='FOLDER',
                        help='folder of LLM abstract flag files, one per application (properties/abstract_flags/<model>); default: the generic rules of ml/concepts.py only')
    parser.add_argument('--seeds', type=int, default=3,
                        help='cold-start sessions per policy; historical policies run once per fit')
    parser.add_argument('--historical-fits', type=int, default=1, metavar='N',
                        help='fits of every historical model per target (default 1); fit i uses seed i, '
                             'and its sessions are written with seed i')
    parser.add_argument('--fit-fraction', type=float, default=1.0, metavar='F',
                        help="share of every training platform's builds drawn for each fit (default 1: all); "
                             'below 1 the fits also differ for deterministic models')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--prompt', type=int, default=512)
    parser.add_argument('--generate', type=int, default=128)
    parser.add_argument('--initial', type=int, default=2)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--model', nargs='+', choices=MODEL_TYPES,
                        help='Restrict local models for a small run; default: every model.')
    parser.add_argument('--pretrained', '--historical', nargs='+', dest='pretrained',
                        choices=['none'] + [name for name in MODEL_TYPES if name != 'random'],
                        help='Restrict pretrained models; default: none plus every learned model '
                             '(--historical is an old alias).')
    parser.add_argument('--compact-bayes', action='store_true',
                        help='Compatibility flag; compact Bayesian ridge is now always enabled.')
    args = parser.parse_args()
    if args.seeds < 1 or not 2 <= args.initial <= args.steps <= 25 or args.jobs == 0:
        parser.error('require seeds >= 1, 2 <= initial <= steps <= 25, and jobs != 0')
    if args.historical_fits < 1 or not 0 < args.fit_fraction <= 1:
        parser.error('require --historical-fits >= 1 and 0 < --fit-fraction <= 1')
    cross = args.transfer in CROSS_APPLICATION_TRANSFERS
    if not cross and (args.pretrain_data or args.pretrain_apps or args.app_properties or args.abstract_flags):
        parser.error('--pretrain-data, --pretrain-apps, --app-properties and --abstract-flags '
                     'require --transfer application or --transfer nothing-fixed')
    if args.abstract_flags:
        if not Path(args.abstract_flags).is_dir():
            parser.error(f'--abstract-flags: no folder {args.abstract_flags}')
        # Read by ml.transfer.abstract_flags, also in the joblib workers
        os.environ[ABSTRACT_FLAGS_VARIABLE] = str(Path(args.abstract_flags).resolve())
    if args.transfer == 'application' and args.train_on != 'all':
        parser.error('--train-on selects other platforms; --transfer application trains on the target platform')
    if cross and args.pretrain_apps and args.app in args.pretrain_apps:
        parser.error('--pretrain-apps must not contain the target application (--app)')
    if args.compact_bayes:
        from compact_bayes import activate
        activate()
    args.data = args.data or [str(DEFAULT_RESULTS[args.app])]
    name = 'llama' if args.app == 'llama.cpp' else args.app
    args.output = args.output or ROOT / f'active-sampling/{name}-all-policies-replay.csv'
    history = None
    with tempfile.TemporaryDirectory(prefix='llama-replay-') as temporary:
        table = load_table(sanitized_paths(args.data, temporary), args.app, skip_invalid_json=True,
                           prompt=args.prompt, generate=args.generate)
        if cross:
            others = [app for app in (args.pretrain_apps or DEFAULT_RESULTS) if app != args.app]
            paths = args.pretrain_data or [str(DEFAULT_RESULTS[app]) for app in others
                                           if DEFAULT_RESULTS[app].exists()]
            history = training_data(sanitized_paths(paths, temporary), args.app, applications=others,
                                    prompt=args.prompt, generate=args.generate)
    if cross:
        # The same exclusions as for the target; relative performance is recomputed per application
        # and platform when the historical models are fitted (CrossApplicationModel)
        history = history[~history.platform.isin(args.exclude_platform)]
        if args.gpu_compiler:
            history = gpu_compiler_filter(history, args.gpu_compiler, 'history: ')
    for platform in args.exclude_platform:
        print(f'{platform}: excluded ({(table.platform == platform).sum()} builds)', flush=True)
    table = table[~table.platform.isin(args.exclude_platform)]
    if args.gpu_compiler and cross:
        # Per application, as for the history: MILC records no GPU compiler and keeps its builds
        table = gpu_compiler_filter(table, args.gpu_compiler).copy()
        table['relative'] = table.performance / table.groupby('platform').performance.transform('max')
    elif args.gpu_compiler:
        gpu = table.platform.str.contains('+ CUDA device', regex=False)
        compiler = table['cfg.gpu_compiler'] if 'cfg.gpu_compiler' in table else 'default'
        dropped = gpu & (compiler != args.gpu_compiler)
        for platform, count in table[dropped].platform.value_counts().sort_index().items():
            print(f'{platform}: {count} builds without --gpu-compiler {args.gpu_compiler} left out', flush=True)
        table = table[~dropped].copy()
        # Relative performance against the best build that remains
        table['relative'] = table.performance / table.groupby('platform').performance.transform('max')
    pools = [(platform, app_options(pool).reset_index(drop=True))
             for platform, pool in table.groupby('platform')]
    # A pool with no more builds than the budget would be measured completely: it is no target,
    # but its builds still train the historical models of the other targets.
    small = [(platform, len(pool)) for platform, pool in pools if len(pool) <= args.steps]
    for platform, size in small:
        print(f'{platform}: only {size} builds (<= --steps {args.steps}): not a target'
              + ('' if cross else ', still used to train historical models'), flush=True)
    pools = [(platform, pool) for platform, pool in pools if len(pool) > args.steps]
    if cross:
        select_history = partial(cross_application_history, args.transfer, history, args.app)
        where = 'on other platforms' if args.transfer == NOTHING_FIXED else 'here'
        missing = [platform for platform, _ in pools if select_history(platform).empty]
        for platform in missing:
            print(f'{platform}: no other application measured {where}: not a target', flush=True)
        pools = [(platform, pool) for platform, pool in pools if platform not in missing]
        for platform, _ in pools:
            builds = select_history(platform)
            counts = ', '.join(f'{app} {count}' for app, count in builds.application.value_counts().sort_index().items())
            print(f'{platform}: historical models fitted on {counts} builds', flush=True)
    if not pools:
        if args.transfer == NOTHING_FIXED:
            parser.error('no target pool contains more builds than --steps and has training data on other platforms')
        parser.error('no target pool contains more builds than --steps'
                     + (' and has other applications on its platform' if cross else ''))
    local_models = args.model or list(MODEL_TYPES)
    platforms = table.platform.nunique()
    if not cross and args.pretrained is None and platforms < 2:
        # Historical models are fitted on the other machines: with one machine only cold starts are possible.
        print(f'{args.app}: data from one machine only: running cold-start policies only', flush=True)
        args.pretrained = ['none']
    sources = args.pretrained or ['none'] + [m for m in MODEL_TYPES if m != 'random']
    if not cross and any(s != 'none' for s in sources) and platforms < 2:
        parser.error('historical fitting requires data from at least two platforms')
    if args.train_on == 'gpu' and not is_gpu((history if args.transfer == NOTHING_FIXED else table).platform).any():
        parser.error('--train-on gpu: the data has no GPU platform')

    # A sidecar prevents resuming an output with different data or sampling rules.
    canonical = table.reindex(columns=sorted(table.columns)).sort_values(
        ['application', 'platform'] + sorted(c for c in table if c.startswith('cfg.')))
    metadata = {'evaluation_schema': 9, 'budget': args.steps,  # new schema requires a fresh output
                **({} if args.app == 'llama.cpp' else {'application': args.app}),
                **({'excluded_platforms': sorted(args.exclude_platform)} if args.exclude_platform else {}),
                **({'gpu_compiler': args.gpu_compiler} if args.gpu_compiler else {}),
                **({'train_on': args.train_on} if args.train_on != 'all' else {}),
                **({'historical_fits': args.historical_fits} if args.historical_fits != 1 else {}),
                **({'fit_fraction': args.fit_fraction} if args.fit_fraction != 1 else {}),
                **({'transfer': args.transfer,
                    'pretrain_applications': sorted(history.application.unique()),
                    # Shared concepts of the applications' own options (ml/concepts.py); outputs of
                    # earlier versions (compiler flags only) have no such entry and are not resumed
                    'shared_concepts': True,
                    'app_properties': str(args.app_properties or 'properties/GPT_6.2_Medium'),
                    # Shared concepts restricted to those the target application has (target_concepts)
                    'target_concepts': True,
                    # LLM classification of the options into abstract flags (--abstract-flags), if any
                    **({'abstract_flags': args.abstract_flags, 'abstract_flags_sha256': hashlib.sha256(b''.join(
                        path.name.encode() + path.read_bytes() for path in sorted(Path(args.abstract_flags).glob('*.json'))
                    )).hexdigest()} if args.abstract_flags else {}),
                    'history_sha256': hashlib.sha256(
                        history.reindex(columns=sorted(history.columns)).sort_values(
                            ['application', 'platform', 'run_id']).to_csv(index=False).encode()).hexdigest()}
                   if cross else {}),
                'initial': args.initial, 'prompt': args.prompt, 'generate': args.generate,
                # Start builds: the pretrained model's top picks (earlier outputs: half random)
                'start': 'pretrained-top-initial',
                'compact_bayes': True,
                'data_sha256': hashlib.sha256(canonical.to_csv(index=False).encode()).hexdigest()}
    manifest = args.output.with_suffix('.metadata.json')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            parser.error('output metadata differs; use a new --output path')
    elif args.output.exists():
        parser.error('existing output has no metadata sidecar; use a new --output path')
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
    record_run(args.output.with_suffix('.run-info.json'), metadata)
    seen = set()
    if args.output.exists():
        for row in pd.read_csv(args.output, keep_default_na=False).itertuples():
            seen.add((row.platform, row.pretrained,
                      row.model.removeprefix('corrected-'), row.seed))
    policies = [(source, local) for source in sources for local in local_models
                if source == 'none' or local != 'random']
    fits = ('historical policies run once' if args.historical_fits == 1 else
            f'{args.historical_fits} fits of every historical model per target')
    if args.fit_fraction != 1:
        fits += f', each on {args.fit_fraction:.0%} of every training platform'
    print(f'{len(policies)} policies, {len(pools)} targets, {args.seeds} cold-start seeds; {fits}', flush=True)
    fields = ['model', 'seed', *[f'best@{n}' for n in range(args.initial + 1, args.steps + 1)],
              'model_pick', 'rank_correlation', 'seconds', 'platform', 'pretrained', 'application', 'workload']
    if cross:
        fields += ['transfer', 'trained_on']
    with Parallel(n_jobs=args.jobs, return_as='generator_unordered', batch_size=1) as parallel:
        for platform, pool in pools:
            # Per target: every historical fit in parallel, then every session in one batch, so that
            # workers only wait for stragglers once per target (results do not depend on the order).
            pending = {}
            for source_name in sources:
                cases = [(local, seed) for source, local in policies if source == source_name
                         for seed in (range(args.seeds) if source == 'none' else range(args.historical_fits))
                         if (platform, source_name, local, seed) not in seen]
                if cases:
                    pending[source_name] = cases
            training = select_history(platform) if cross else table[table.platform != platform]
            transfer = (args.app, args.app_properties) if cross else None
            if args.train_on == 'gpu':
                training = training[is_gpu(training.platform)]
            if training.empty:
                for source_name in [s for s in pending if s != 'none']:
                    print(f'{platform}: no other GPU platform to fit historical={source_name} on: skipped',
                          flush=True)
                    del pending[source_name]
            if not pending:
                continue
            fits = [(source_name, seed) for source_name, cases in pending.items() if source_name != 'none'
                    for seed in sorted({seed for _, seed in cases})]
            if fits:
                print(f'{platform}: fitting {len(fits)} historical models', flush=True)
            priors = {}
            for source_name, fit, prior in parallel(
                    delayed(fit_prior)(source_name, training, pool, seed, args.fit_fraction, args.compact_bayes,
                                       transfer, transfer_mode=args.transfer)
                    for source_name, seed in fits):
                priors[source_name, fit] = prior
            for source_name, cases in pending.items():
                fitted = ('' if args.historical_fits == 1 or source_name == 'none'
                          else f', {len({seed for _, seed in cases})} fits')
                print(f'{platform}: historical={source_name}{fitted}, {len(cases)} sessions', flush=True)
            results = parallel(delayed(run_case)(local, pool, priors.get((source_name, seed)), source_name,
                               args.steps, args.initial, seed, args.compact_bayes)
                               for source_name, cases in pending.items() for local, seed in cases)
            for result in results:
                tables = result.pop('_evaluation')
                if cross:
                    result.update(transfer=args.transfer,
                                  trained_on='+'.join(sorted(training.application.unique())))
                identity = {key: result[key] for key in ('application', 'platform', 'pretrained', 'model', 'seed', 'workload',
                                                          *(['transfer', 'trained_on'] if cross else []))}
                save_tables(args.output.with_suffix(''), tables, identity, append=True)
                header = not args.output.exists()
                with args.output.open('a', newline='') as output:
                    writer = csv.DictWriter(output, fieldnames=fields)
                    if header:
                        writer.writeheader()
                    writer.writerow(result)
    print(f'Saved {args.output} and .convergence/.improvement/.quality/.final/.sampling/.timings.csv sidecars', flush=True)


if __name__ == '__main__':
    main()
