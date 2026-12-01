#!/usr/bin/env python3
"""Replay every cold and historical/local policy on the benchmark pools of one application.

llama.cpp by default; --app gromacs/warpx/milc for the others.

Portable version of the temporary dphpc_fullgrid.py experiment runner.
Run from the repository root. See replay_experiments.md for commands.
"""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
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
    parser.add_argument('--seeds', type=int, default=3,
                        help='cold-start sessions per policy; historical policies run once')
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
    if args.compact_bayes:
        from compact_bayes import activate
        activate()
    args.data = args.data or [str(DEFAULT_RESULTS[args.app])]
    name = 'llama' if args.app == 'llama.cpp' else args.app
    args.output = args.output or ROOT / f'active-sampling/{name}-all-policies-replay.csv'
    with tempfile.TemporaryDirectory(prefix='llama-replay-') as temporary:
        table = load_table(sanitized_paths(args.data, temporary), args.app, skip_invalid_json=True,
                           prompt=args.prompt, generate=args.generate)
    for platform in args.exclude_platform:
        print(f'{platform}: excluded ({(table.platform == platform).sum()} builds)', flush=True)
    table = table[~table.platform.isin(args.exclude_platform)]
    if args.gpu_compiler:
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
        print(f'{platform}: only {size} builds (<= --steps {args.steps}): not a target, '
              f'still used to train historical models', flush=True)
    pools = [(platform, pool) for platform, pool in pools if len(pool) > args.steps]
    if not pools:
        parser.error('no target pool contains more builds than --steps')
    local_models = args.model or list(MODEL_TYPES)
    platforms = table.platform.nunique()
    if args.pretrained is None and platforms < 2:
        # Historical models are fitted on the other machines: with one machine only cold starts are possible.
        print(f'{args.app}: data from one machine only: running cold-start policies only', flush=True)
        args.pretrained = ['none']
    sources = args.pretrained or ['none'] + [m for m in MODEL_TYPES if m != 'random']
    if any(s != 'none' for s in sources) and platforms < 2:
        parser.error('historical fitting requires data from at least two platforms')
    if args.train_on == 'gpu' and not is_gpu(table.platform).any():
        parser.error('--train-on gpu: the data has no GPU platform')

    # A sidecar prevents resuming an output with different data or sampling rules.
    canonical = table.reindex(columns=sorted(table.columns)).sort_values(
        ['application', 'platform'] + sorted(c for c in table if c.startswith('cfg.')))
    metadata = {'evaluation_schema': 9, 'budget': args.steps,  # new schema requires a fresh output
                **({} if args.app == 'llama.cpp' else {'application': args.app}),
                **({'excluded_platforms': sorted(args.exclude_platform)} if args.exclude_platform else {}),
                **({'gpu_compiler': args.gpu_compiler} if args.gpu_compiler else {}),
                **({'train_on': args.train_on} if args.train_on != 'all' else {}),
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
    print(f'{len(policies)} policies, {len(pools)} targets, {args.seeds} cold-start seeds; historical policies run once', flush=True)
    fields = ['model', 'seed', *[f'best@{n}' for n in range(args.initial + 1, args.steps + 1)],
              'model_pick', 'rank_correlation', 'seconds', 'platform', 'pretrained', 'application', 'workload']
    with Parallel(n_jobs=args.jobs, return_as='generator_unordered', batch_size=1) as parallel:
        for platform, pool in pools:
            for source_name in sources:
                pending = [(local, seed) for source, local in policies if source == source_name
                           for seed in (range(args.seeds) if source == 'none' else [0])
                           if (platform, source_name, local, seed) not in seen]
                if not pending:
                    continue
                prior = None
                if source_name != 'none':
                    training = table[table.platform != platform]
                    if args.train_on == 'gpu':
                        training = training[is_gpu(training.platform)]
                    if training.empty:
                        print(f'{platform}: no other GPU platform to fit historical={source_name} on: skipped',
                              flush=True)
                        continue
                    training = app_options(training)
                    prior = FrozenPoolPredictions(MODEL_TYPES[source_name]().fit(training), pool)
                print(f'{platform}: historical={source_name}, {len(pending)} sessions', flush=True)
                results = parallel(delayed(run_case)(local, pool, prior, source_name,
                                   args.steps, args.initial, seed, args.compact_bayes)
                                   for local, seed in pending)
                for result in results:
                    tables = result.pop('_evaluation')
                    identity = {key: result[key] for key in ('application', 'platform', 'pretrained', 'model', 'seed', 'workload')}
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
