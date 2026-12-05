#!/usr/bin/env python3
"""Simulate `python -m ml.main evaluate --mode live` for one transfer approach, on measured builds only.

Nothing is built: a session samples from the measured builds of its target (application, platform), and a
measurement reveals the recorded performance. Everything else is the live session's (ml/live.py):
the pretrained model is fitted once on the history live would see, its top picks are the start builds,
then the local model corrects it (UCB), and the per-round evaluation CSVs get the identity columns of live.

--approach (what the pretrained model is fitted on; the target is always one application on one platform):
  fixed-application  approach 1, new hardware: the same application on the OTHER platforms
                     (live: --transfer platform, the default)
  fixed-hardware     approach 2, new application: the OTHER applications measured on the SAME platform
                     (live: --transfer application, ml/transfer.py CrossApplicationModel)
  neither-fixed      approach 3, new application on new hardware: the OTHER applications on the OTHER
                     platforms; nothing of the target application and nothing measured on the target
                     platform (the CPU-only and the CUDA runs of one machine are two platforms, as in approach 1)
                     (live: --transfer nothing-fixed, ml/nothing_fixed.py NothingFixedModel)

What each approach is fitted on is decided in one place for live and every replay:
ml/transfer.py pretraining_history and fit_pretrained.

Like live, the history is everything in the results folders (minus --exclude-platform), but builds the live
harness would not build are left out of target and history, with a warning per platform: Vulkan platforms,
and on CUDA platforms GPU code of another compiler than clang (nvcc builds pass the flags to the CPU code only).

Output: one run folder (--output) with evaluation.<table>.csv, read by
the notebooks evaluation/<n>-<approach>.ipynb, plus sessions.csv (one row per session, used to resume),
metadata.json and run-info.json. Rerunning the same command resumes: finished sessions are skipped.

  .venv/bin/python active-sampling/simulate_approaches.py --approach fixed-application --app gromacs
  .venv/bin/python active-sampling/simulate_approaches.py --approach fixed-hardware --app warpx --jobs 12
  .venv/bin/python active-sampling/simulate_approaches.py --approach neither-fixed --app milc --pretrained none
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

# One BLAS thread per worker, set before numpy loads: the sessions run in parallel processes, and the results
# do not depend on the number of cores (multithreaded BLAS sums in another order)
for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ml.active_sampling import replay_session
from ml.evaluation_trace import save_tables, session_identity, validate_budget
from ml.load import DEFAULT_RESULTS, HW, app_options, columns, load_table, strip
from ml.models import MODEL_TYPES, SINGLE_MACHINE_TWINS
from ml.models.common import configs, option_values, unseen_count
from ml.transfer import (ABSTRACT_FLAGS_VARIABLE, DEFAULT_PROPERTIES, NOTHING_FIXED, fit_pretrained,
                         pretraining_history, training_data)


APPROACHES = ('fixed-application', 'fixed-hardware', 'neither-fixed')
# The live --transfer of each approach, also the value of the transfer column
TRANSFER = {'fixed-application': 'platform', 'fixed-hardware': 'application', 'neither-fixed': NOTHING_FIXED}


class FrozenPoolPredictions:
    """The pretrained model's predictions for the target's builds, computed once: it is not refitted in a session."""

    def __init__(self, source, pool):
        builds = configs(pool)
        hardware = {strip(c): pool[c].iloc[0] for c in columns(pool, HW)}
        means, spreads = source.predict_performance(hardware, builds)
        self.options = tuple(builds[0])
        self.values = {self.key(build): (mean, spread) for build, mean, spread in zip(builds, means, spreads)}

    def key(self, build):
        return tuple(build[option] for option in self.options)

    def predict_performance(self, hardware, builds):
        return np.asarray([self.values[self.key(build)] for build in builds]).T


def fit_prior(approach, source_name, training, pool, fit, fraction, application, properties):
    """Fit one pretrained model and freeze its predictions for the target's builds.

    Fit 0 is the live fit: all runs and the model's default constructor. Further fits (--historical-fits)
    use random_state=fit and, with fraction < 1, a share of every training platform (per application and
    platform for the other approaches), so that deterministic models vary as well.
    """
    if fraction < 1 and fit != 0:
        groups = 'platform' if approach == 'fixed-application' else ['application', 'platform']
        training = training.groupby(groups, group_keys=False).sample(frac=fraction, random_state=fit)
    model_type = MODEL_TYPES[source_name]
    if fit != 0 and 'random_state' in inspect.signature(model_type.__init__).parameters:
        model_type = partial(model_type, random_state=fit)
    model = fit_pretrained(TRANSFER[approach], model_type, training, application, pool.platform.iloc[0], properties)
    # As live: option values of the target the pretrained model never saw
    unseen = unseen_count(model.values, option_values(pool))
    return source_name, fit, FrozenPoolPredictions(model, pool), unseen


def run_case(local, pool, source, source_name, steps, initial, seed):
    """One replayed session; best@n of the start builds is left out (they are not chosen by the model).
    The local model gets random_state=seed, as live (--seed): seed 0 is the models' default, and the seeds of a
    stochastic local model (small-mlp, forests, ...) are real repeats instead of the same fit every time."""
    result = replay_session(local, pool, steps, initial, seed, source, evaluation=True, random_state=seed)
    for step in range(1, initial + 1):
        del result[f'best@{step}']
    # Only llama.cpp records a workload (pp/tg phases); the other applications have a fixed one.
    workload = pool.workload.iloc[0] if 'workload' in pool else ''
    return dict(result, platform=pool.platform.iloc[0],
                pretrained=source_name, application=pool.application.iloc[0], workload=workload)


def live_builds(table, label=''):
    """Leave out the builds the live harness would not build, with a warning per platform: every build of a
    Vulkan platform, and on CUDA platforms GPU code of another compiler than clang (only for applications
    that record the GPU compiler; MILC records none). Relative performance is then recomputed against the
    best build that remains."""
    vulkan = table.platform.str.contains('+ Vulkan device', regex=False)
    cuda = table.platform.str.contains('+ CUDA device', regex=False)
    compiler = table['cfg.gpu_compiler'] if 'cfg.gpu_compiler' in table else pd.Series(np.nan, table.index)
    known = compiler.notna() & (compiler != 'default')
    recorded = (cuda & known).groupby(table.application).transform('any')
    left = vulkan | (cuda & recorded & (compiler != 'clang'))
    if not left.any():
        return table
    for (app, platform), count in table[left].groupby(['application', 'platform']).size().items():
        reason = 'Vulkan platform' if '+ Vulkan device' in platform else 'GPU code not built by clang'
        print(f'WARNING {label}{app} / {platform}: {count} builds left out ({reason}; live does not build them)',
              flush=True)
    table = table[~left].copy()
    table['relative'] = table.performance / table.groupby(['application', 'platform']).performance.transform('max')
    return table


def git_state():
    """Commit of the repository and its uncommitted changes (None outside a Git checkout)."""
    def git(*arguments):
        result = subprocess.run(['git', '-C', str(ROOT), *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    changes = git('status', '--porcelain', '--untracked-files=no')
    return {'commit': git('rev-parse', 'HEAD'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'uncommitted_changes': changes.splitlines() if changes else []}


def record_run(path, metadata):
    """Append one entry per start (fresh or resumed), so every result row has a known code version."""
    runs = json.loads(path.read_text()) if path.exists() else []
    runs.append({'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 'git': git_state(), 'data_sha256': metadata['data_sha256'],
                 'command': [sys.executable, *sys.argv]})
    path.write_text(json.dumps(runs, indent=2) + '\n')


def sanitized_paths(paths, temporary):
    """ZIP files without macOS metadata and malformed benchmark JSON (copied to `temporary`)."""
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


def data_hash(table, keys):
    return hashlib.sha256(table.reindex(columns=sorted(table.columns)).sort_values(keys)
                          .to_csv(index=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--approach', required=True, choices=APPROACHES)
    parser.add_argument('--app', default='llama.cpp', choices=sorted(DEFAULT_RESULTS),
                        help='target application (default: llama.cpp)')
    parser.add_argument('--data', nargs='+', help="result folders/ZIPs of --app; default: its results folder")
    parser.add_argument('--pretrain-data', nargs='+',
                        help='fixed-hardware, neither-fixed: result folders/ZIPs of the other applications; '
                             'default: their results folders')
    parser.add_argument('--pretrain-apps', nargs='+', choices=sorted(DEFAULT_RESULTS),
                        help='fixed-hardware, neither-fixed: only these applications (default: all but --app)')
    parser.add_argument('--app-properties', help='fixed-hardware, neither-fixed: folder with one properties JSON '
                                                 'per application (default: properties/GPT_6.2_Medium)')
    parser.add_argument('--abstract-flags', metavar='FOLDER',
                        help='fixed-hardware, neither-fixed: folder of LLM abstract flag files '
                             '(as live --abstract-flags); default: the rules of ml/concepts.py only')
    parser.add_argument('--exclude-platform', nargs='+', default=[], metavar='PLATFORM',
                        help='platform names (exact) left out entirely: neither target nor history')
    parser.add_argument('--output', type=Path, help='run folder; default: active-sampling/simulations/<approach>/<app>')
    parser.add_argument('--model', nargs='+', choices=MODEL_TYPES, help='local models; default: every model except the hardware models that are identical to their '
                             'no-hardware twin on one machine (ml/models SINGLE_MACHINE_TWINS)')
    parser.add_argument('--pretrained', nargs='+', choices=['none'] + [m for m in MODEL_TYPES if m != 'random'],
                        help='pretrained models; default: none plus every learned model')
    parser.add_argument('--no-cold-starts', action='store_true',
                        help='run only the pretrained sessions: cold starts (pretrained none) do not depend '
                             'on the approach, so one run of them (e.g. with fixed-application) serves all')
    parser.add_argument('--seeds', type=int, default=3, help='cold-start sessions per local model (default: 3); seed s = start builds and random_state of '
                             'the local model')
    parser.add_argument('--historical-fits', type=int, default=1, metavar='N',
                        help='fits of every pretrained model per target (default 1, the live fit); '
                             'fit i uses seed i and its sessions are written with seed i')
    parser.add_argument('--fit-fraction', type=float, default=1.0, metavar='F',
                        help='share of every training platform drawn for fits 1, 2, ... (default 1: all); '
                             'fit 0 always uses all runs, as live')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--initial', type=int, default=2)
    parser.add_argument('--prompt', type=int, default=512)
    parser.add_argument('--generate', type=int, default=128)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    try:
        validate_budget(args.steps, args.initial)
    except ValueError as error:
        parser.error(str(error))
    if args.seeds < 1 or args.jobs == 0:
        parser.error('require --seeds >= 1 and --jobs != 0')
    if args.historical_fits < 1 or not 0 < args.fit_fraction <= 1:
        parser.error('require --historical-fits >= 1 and 0 < --fit-fraction <= 1')
    cross = args.approach != 'fixed-application'
    if not cross and (args.pretrain_data or args.pretrain_apps or args.app_properties or args.abstract_flags):
        parser.error('--pretrain-data, --pretrain-apps, --app-properties and --abstract-flags '
                     'need the other applications: not with --approach fixed-application')
    if cross and args.pretrain_apps and args.app in args.pretrain_apps:
        parser.error('--pretrain-apps must not contain the target application (--app)')
    if args.abstract_flags:
        if not Path(args.abstract_flags).is_dir():
            parser.error(f'--abstract-flags: no folder {args.abstract_flags}')
        # Read by ml.transfer.abstract_flags, also in the joblib workers
        os.environ[ABSTRACT_FLAGS_VARIABLE] = str(Path(args.abstract_flags).resolve())
    sources = args.pretrained or ['none'] + [m for m in MODEL_TYPES if m != 'random']
    if args.no_cold_starts:
        sources = [source for source in sources if source != 'none']
        if not sources:
            parser.error('--no-cold-starts leaves no pretrained model to run')
    name = 'llama' if args.app == 'llama.cpp' else args.app
    args.output = args.output or ROOT / 'active-sampling' / 'simulations' / args.approach / name

    # Data: the target application, and for approaches 2 and 3 the other applications
    history = None
    with tempfile.TemporaryDirectory(prefix='simulate-approaches-') as temporary:
        table = load_table(sanitized_paths(args.data or [str(DEFAULT_RESULTS[args.app])], temporary), args.app,
                           skip_invalid_json=True, prompt=args.prompt, generate=args.generate)
        if cross:
            others = [app for app in (args.pretrain_apps or DEFAULT_RESULTS) if app != args.app]
            paths = args.pretrain_data or [str(DEFAULT_RESULTS[app]) for app in others
                                           if DEFAULT_RESULTS[app].exists()]
            history = training_data(sanitized_paths(paths, temporary), args.app, applications=others,
                                    prompt=args.prompt, generate=args.generate)
    for platform in args.exclude_platform:
        print(f'{platform}: excluded ({(table.platform == platform).sum()} builds)', flush=True)
    table = table[~table.platform.isin(args.exclude_platform)]
    table = live_builds(table)
    if cross:
        history = live_builds(history[~history.platform.isin(args.exclude_platform)], 'history: ')

    # Targets: platforms with more builds than the budget, and a history for the pretrained models
    pools = []
    for platform, pool in table.groupby('platform'):
        pool = app_options(pool).reset_index(drop=True)
        training = pretraining_history(TRANSFER[args.approach], table, history, args.app, platform)
        if len(pool) <= args.steps:
            print(f'{platform}: only {len(pool)} builds (<= --steps {args.steps}): not a target', flush=True)
        elif training.empty and sources != ['none']:
            print(f'{platform}: no history for {args.approach}: not a target', flush=True)
        else:
            pools.append((platform, pool, training))
    if not pools:
        parser.error('no target: every pool has at most --steps builds or no history')

    # A sidecar prevents resuming an output with different data or settings
    # simulation_schema 2: fit 0 always on all runs; 3: the local model is seeded with the session seed
    metadata = {'simulation_schema': 3, 'approach': args.approach, 'application': args.app,
                'budget': args.steps, 'initial': args.initial, 'prompt': args.prompt, 'generate': args.generate,
                'historical_fits': args.historical_fits, 'fit_fraction': args.fit_fraction,
                'excluded_platforms': sorted(args.exclude_platform),
                'start': 'pretrained-top-initial', 'compact_bayes': True,
                'data_sha256': data_hash(table, ['platform', *sorted(c for c in table if c.startswith('cfg.'))])}
    if cross:
        metadata.update(pretrain_applications=sorted(history.application.unique()),
                        app_properties=str(args.app_properties or DEFAULT_PROPERTIES.name),
                        abstract_flags=args.abstract_flags and {
                            'folder': args.abstract_flags, 'sha256': hashlib.sha256(b''.join(
                                path.name.encode() + path.read_bytes()
                                for path in sorted(Path(args.abstract_flags).glob('*.json')))).hexdigest()},
                        history_sha256=data_hash(history, ['application', 'platform', 'run_id']))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, sessions = args.output / 'metadata.json', args.output / 'sessions.csv'
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            parser.error(f'{manifest} differs from these settings or data; use a new --output folder')
    elif sessions.exists():
        parser.error(f'{sessions} has no metadata.json; use a new --output folder')
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
    record_run(args.output / 'run-info.json', metadata)
    seen = set()
    if sessions.exists():
        for row in pd.read_csv(sessions, keep_default_na=False).itertuples():
            seen.add((row.platform, row.pretrained, row.model.removeprefix('corrected-'), row.seed))

    # Pretrained models still include the hardware models: they are fitted on several machines
    local_models = args.model or [name for name in MODEL_TYPES if name not in SINGLE_MACHINE_TWINS]
    policies = [(source, local) for source in sources for local in local_models
                if source == 'none' or local != 'random']
    print(f'{args.approach}, {args.app}: {len(policies)} policies, {len(pools)} targets, {args.seeds} cold-start '
          f'seeds, {args.historical_fits} fit(s) of every pretrained model per target', flush=True)
    fields = ['model', 'seed', *[f'best@{n}' for n in range(args.initial + 1, args.steps + 1)],
              'model_pick', 'rank_correlation', 'seconds', 'platform', 'pretrained', 'unseen_values',
              'application', 'workload', 'transfer', 'trained_on']
    with Parallel(n_jobs=args.jobs, return_as='generator_unordered', batch_size=1) as parallel:
        for platform, pool, training in pools:
            pending = {}
            for source_name in sources:
                cases = [(local, seed) for source, local in policies if source == source_name
                         for seed in (range(args.seeds) if source == 'none' else range(args.historical_fits))
                         if (platform, source_name, local, seed) not in seen]
                if cases:
                    pending[source_name] = cases
            if not pending:
                continue
            trained_on = sorted(training.application.unique())
            fits = [(source_name, seed) for source_name, cases in pending.items() if source_name != 'none'
                    for seed in sorted({seed for _, seed in cases})]
            if fits:
                platforms = training.platform.nunique()
                print(f'{platform}: fitting {len(fits)} pretrained models on {len(training)} builds '
                      f'({"+".join(trained_on)}, {platforms} platform{"s" * (platforms != 1)})', flush=True)
            priors = {}
            for source_name, fit, prior, unseen in parallel(
                    delayed(fit_prior)(args.approach, source_name, training, pool, seed, args.fit_fraction,
                                       args.app, args.app_properties)
                    for source_name, seed in fits):
                priors[source_name, fit] = prior, unseen
            print(f'{platform}: {sum(map(len, pending.values()))} sessions', flush=True)
            results = parallel(delayed(run_case)(local, pool, priors.get((source_name, seed), (None,))[0],
                                                 source_name, args.steps, args.initial, seed)
                               for source_name, cases in pending.items() for local, seed in cases)
            for result in results:
                tables = result.pop('_evaluation')
                source_name = result['pretrained']
                # The identity columns of a live session (ml/live.py run_session)
                identity = session_identity(result['application'], platform, source_name, result['model'],
                                            result['seed'], result['workload'],
                                            unseen_values=priors.get((source_name, result['seed']), (None, None))[1],
                                            transfer=TRANSFER[args.approach],
                                            trained_on=() if source_name == 'none' else trained_on)
                save_tables(args.output / 'evaluation', tables, identity, append=True)
                header = not sessions.exists()
                with sessions.open('a', newline='') as output:
                    writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
                    if header:
                        writer.writeheader()
                    writer.writerow({**result, **identity})
    print(f'Saved {args.output}: evaluation.<table>.csv, sessions.csv, metadata.json', flush=True)


if __name__ == '__main__':
    main()
