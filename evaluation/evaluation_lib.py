"""Shared code of the active sampling evaluation notebooks in this folder.

  0-data-analysis.ipynb        the measured builds only: how much does the build matter per hardware?
  1-fixed-application.ipynb    approach 1, new hardware
  2-fixed-hardware.ipynb       approach 2, new application
  3-neither-fixed.ipynb        approach 3, new application on new hardware

The sessions come from active-sampling/simulate_approaches.py (active-sampling/simulations/run.sh writes
active-sampling/simulations/<approach>/<app>) or from live sessions (ml.main evaluate --mode live).
`evaluate` loads one (approach, application) and computes everything the figures need; the `figure_*`
functions draw them, so every notebook presents an approach the same way.

Main metric: AUC = mean best build so far (% of the reference) over the steps after the start builds;
per pair the mean over seeds/fits per target platform, then the mean over the targets. Over applications:
the mean of the per-application AUC (average AUC).
"""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Patch, Rectangle
from scipy.special import gammaln

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from ml.load import APPS as APPS_LOAD, CFG, DEFAULT_RESULTS, app_options, load_table, parse_run, read_runs, strip  # noqa: E402
from ml.transfer import NOTHING_FIXED  # noqa: E402

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
pd.set_option("display.precision", 2)

# ---------------------------------------------------------------------------------------------------------
# Names and settings
APPS = ["llama.cpp", "gromacs", "milc", "warpx"]
FOLDER = {"llama.cpp": "llama", "gromacs": "gromacs", "warpx": "warpx", "milc": "milc"}
UNIT = {"llama.cpp": "tokens/s", "gromacs": "ns/day", "warpx": "particle-steps/s", "milc": "trajectories/s"}
APPROACHES = {"fixed-application": "1 fixed-application (new hardware)",
              "fixed-hardware": "2 fixed-hardware (new application)",
              "neither-fixed": "3 neither-fixed (new application on new hardware)"}
# the transfer column the sessions record (simulate_approaches.py TRANSFER: the live --transfer of the approach)
TRANSFER = {"fixed-application": "platform", "fixed-hardware": "application", "neither-fixed": NOTHING_FIXED}
SIMULATIONS = REPO / "active-sampling" / "simulations"   # active-sampling/simulations/run.sh writes here
# The replays made before simulate_approaches.py (run_all_policies.py, archived): approach 1 only
OLD_REPLAYS = {app: [p for p in [REPO / "evaluation" / "results" / FOLDER[app],
                                 REPO / "evaluation" / "results" / "refits" / FOLDER[app]] if p.exists()]
               for app in APPS}
SHORT = {   # display names; other platforms keep their full name
    "Apple M4": "M4 (Davide CPU)",   # Linux container on the M4; recorded as "-" until 2026-12-05
    "-": "M4 (Davide CPU)",          # the same in the older replays (evaluation/results/*.zip)
    "AMD Ryzen 7 5800X 8-Core Processor": "5800X (Davide CPU)",
    "AMD Ryzen 7 5800X 8-Core Processor + Vulkan device": "5800X+Vulkan (Davide GPU)",
    "AMD Ryzen 7 8845HS w/ Radeon 780M Graphics": "8845HS (Sonja CPU)",
    "AMD Ryzen 9 3900X 12-Core Processor": "3900X (Jakob CPU)",
    "AMD Ryzen Threadripper 1950X 16-Core Processor": "TR1950X (Jakob CPU)",
    "AMD Ryzen Threadripper 1950X 16-Core Processor + CUDA device": "TR1950X+CUDA (Jakob GPU)",
    "Apple M1 Max": "M1 Max (Theo CPU)",
    "Cortex-X925 + CUDA device": "GB10 (Theo GPU)",
    "Intel(R) Core(TM) i5-1038NG7 CPU @ 2.00GHz": "i5-1038NG7 (Magda CPU)",
    "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz + CUDA device": "Xeon E5+5060Ti (Theo GPU)",
    "Intel(R) Xeon(R) Gold 6240 CPU @ 2.60GHz + CUDA device": "Xeon Gold 6240+CUDA",
}
APP_NAME = {"llama.cpp": "llama.cpp", "gromacs": "GROMACS", "milc": "MILC", "warpx": "WarpX"}

COLD = "(cold start)"
RANDOM_PAIR = (COLD, "random")
PAIR = ["historical", "local"]
KEY = ["run", "platform", "pretrained", "model", "seed"]
# Display names of the local models that are identical on one machine (ml/models SINGLE_MACHINE_TWINS): one name
# per twin pair. Not CLI names: `ridge` = --model no-hardware (or hardware), `ridge-pairs` = no-hardware-interactions
# (or hardware-interactions). hardware-three-way is no twin (its local fit differs) and keeps its own name; mapping
# it to ridge-pairs too made the duplicate check drop the no-hardware-interactions sessions.
TWINS = {"hardware": "ridge", "no-hardware": "ridge", "hardware-interactions": "ridge-pairs",
         "no-hardware-interactions": "ridge-pairs"}

# ---------------------------------------------------------------------------------------------------------
# Style
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE, NEUTRAL = "#0b0b0b", "#52514e", "#898781", "#e6e5e0", "#ffffff", "#c3c2b7"
ACCENT, OTHER, BELOW = SERIES[1], "#a9a8a0", "#d65e12"
APP_COLOUR = {"llama.cpp": SERIES[0], "gromacs": SERIES[2], "milc": SERIES[6], "warpx": SERIES[3]}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "font.size": 12,
                     "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Arimo", "Liberation Sans", "DejaVu Sans"],
                     "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                     "legend.fontsize": 10.5})
TITLE_STYLE = dict(loc="left", fontsize=15, fontweight="bold", pad=10)
DASHES = ["-", (0, (5, 2)), (0, (1.2, 1.8)), (0, (7, 2, 1.5, 2))]
BLUES = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
BLUES.set_bad("#f4f4f2")
DIVERGING = LinearSegmentedColormap.from_list(
    "red-gray-blue", ["#a8302f", "#e34948", "#f2b8b5", "#f0efec", "#b7d3f6", "#3987e5", "#184f95"])


def label_bottom(axes, used, text):
    # x label on the lowest used panel of each column; hide unused panels
    rows_, cols_ = axes.shape
    for i, ax in enumerate(axes.flat):
        ax.set_visible(i < used)
    for col in range(cols_):
        last = max((r for r in range(rows_) if r * cols_ + col < used), default=None)
        if last is not None:
            axes[last, col].set_xlabel(text)


def style_axis(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def line_styles(pairs):
    # colour + dash by rank (at most 8 colours stay distinguishable, so 10 pairs = 5 colours × 2 dashes)
    n_dashes = int(np.ceil(len(pairs) / len(SERIES))) or 1
    n_colours = int(np.ceil(len(pairs) / n_dashes)) if pairs else 1
    return {pair: dict(color=SERIES[i % n_colours], ls=DASHES[min(i // n_colours, len(DASHES) - 1)])
            for i, pair in enumerate(pairs)}


# ---------------------------------------------------------------------------------------------------------
# Helpers
def local_family(model):
    name = model.removeprefix("corrected-")
    return TWINS.get(name, name.removeprefix("no-hardware-"))


def same_name_as_measured(platform):
    """Live sessions before 2026-12-05 recorded the GPU model ("<CPU> + NVIDIA GeForce GTX 1660 Ti"); the
    measurements and newer sessions call every NVIDIA GPU "CUDA device" (ml.load.platform_name)."""
    cpu, plus, gpu = str(platform).partition(" + ")
    return f"{cpu} + CUDA device" if plus and gpu not in ("CUDA device", "Vulkan device") else platform


def short(platform):
    return SHORT.get(platform, platform)


def label(pair):
    return f"{pair[0]} → {pair[1]}"


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def evaluation_tables(paths, name):
    # Every evaluation.<name>.csv below the folders and inside the ZIPs, tagged with the run it came from.
    frames = []
    for path in map(Path, paths):
        files = sorted(path.rglob(f"evaluation.{name}.csv")) if path.is_dir() else []
        frames += [pd.read_csv(f, keep_default_na=False, na_values=[""]).assign(run=str(f.parent.relative_to(path)))
                   for f in files]
        for archive_path in [path] if path.suffix == ".zip" else sorted(path.rglob("*.zip")) if path.is_dir() else []:
            with zipfile.ZipFile(archive_path) as archive:
                for member in sorted(m for m in archive.namelist() if m.endswith(f"evaluation.{name}.csv")):
                    with archive.open(member) as handle:
                        frames.append(pd.read_csv(handle, keep_default_na=False, na_values=[""])
                                      .assign(run=f"{archive_path.name}:{Path(member).parent}"))
    if not frames:
        raise FileNotFoundError(f"no evaluation.{name}.csv in {[str(p) for p in paths]}")
    return pd.concat(frames, ignore_index=True)


def expected_best(values, ns):
    # Exact expected best of n uniform random picks without replacement (what random search finds on average).
    v, out = np.sort(np.asarray(values, float)), []
    N, k = len(v), np.arange(1, len(v) + 1)
    log_choose = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)  # noqa: E731
    for n in ns:
        n, weight = min(n, N), np.zeros(N)
        ok = k >= n
        weight[ok] = np.exp(log_choose(k[ok] - 1, n - 1) - log_choose(N, n))
        out.append(weight @ v)
    return np.array(out)


def build_keys(rows):
    # The JSON the evaluation writes for a build (attempted_build), per pool row.
    cols = [c for c in app_options(rows).columns if c.startswith(CFG)]
    return [json.dumps(dict(zip(map(strip, cols), values)), sort_keys=True, default=str)
            for values in rows[cols].itertuples(index=False, name=None)]


def results_paths(approach, app, root=None):
    """Where the sessions of (approach, app) are: active-sampling/simulations/<approach>/<app> (run.sh).
    Approach 1 falls back to the older replays in evaluation/results/ while that simulation is missing."""
    path = Path(root or SIMULATIONS) / approach / FOLDER[app]
    if path.exists():
        return [path]
    if approach == "fixed-application" and OLD_REPLAYS[app]:
        print(f"{APP_NAME[app]}: no {path} yet → the older replays {[str(p.relative_to(REPO)) for p in OLD_REPLAYS[app]]}")
        return OLD_REPLAYS[app]
    return []


# ---------------------------------------------------------------------------------------------------------
# Measured builds (the pools)
_simulate = None


def live_builds(table):
    """active-sampling/simulate_approaches.py live_builds: the builds the simulation replays (no Vulkan
    platforms, on CUDA platforms only GPU code built by clang). One source, so the pools here are its pools."""
    global _simulate
    if _simulate is None:
        spec = importlib.util.spec_from_file_location("simulate_approaches",
                                                      REPO / "active-sampling" / "simulate_approaches.py")
        _simulate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_simulate)
    with quiet():
        return _simulate.live_builds(table)


_pools = {}


def load_pool(app, data=None):
    """Every measured build of `app` the simulation replays (repeated measurements averaged, ml.load), with
    `pct` = % of the best build on that hardware; `platform` is the display name, `platform_name` the recorded one."""
    key = (app, str(data))
    if key not in _pools:
        with quiet():
            pool = load_table([data or DEFAULT_RESULTS[app]], app=app, skip_invalid_json=True)
        pool = live_builds(pool).copy()
        pool["relative"] = pool.performance / pool.groupby("platform").performance.transform("max")
        pool["platform_name"] = pool.platform
        pool["platform"] = pool.platform.map(short)
        pool["pct"] = 100 * pool.relative
        _pools[key] = pool
    return _pools[key].copy()


def default_performance(pool, default_build):
    """Performance of the default build ({option: value}) per platform; empty until it is set."""
    if not default_build:
        return pd.Series(dtype=float)
    missing = [o for o in default_build if CFG + o not in pool]
    if missing:
        raise KeyError(f"DEFAULT_BUILD options not in the data: {missing}")
    match = np.logical_and.reduce([pool[CFG + o].astype(str) == str(v) for o, v in default_build.items()])
    counts = pool[match].groupby("platform").size()
    if (counts > 1).any():
        print("DEFAULT_BUILD matches several builds on", list(counts[counts > 1].index), "→ their mean is used")
    return pool[match].groupby("platform").performance.mean()


# Measured comparison builds (baselines/results/): the build the application's documentation recommends
# ("default", baselines/README.md) and the build an LLM recommended (llm_baseline/). Same benchmark and metric as
# the campaigns. File names: llama.cpp `llama/llama_<official|llm label>_<hardware>[_<toolchain>].json` (llama-bench
# output), MILC `milc/milc_<official-clang|official-single-clang|llm label[-single]>_<hardware>/<time>/benchmark.json`
# (baselines/milc_baseline.py; "-single" = the same build in single precision, PRECISION=1), WarpX
# `warpx/warpx_<official|official-single|llm label>_<hardware>.json` (baselines/warpx_local.py; precision from the
# file's "precision", else "-single" in the name / WarpX's default DOUBLE for official, the LLM config's
# WarpX_PRECISION for LLM builds). GROMACS: no runner yet.
BASELINE_RESULTS = REPO / "baselines" / "results"
LLAMA_TESTS = [[0, 128], [512, 0]]   # (n_prompt, n_gen) of the campaign workload, as in the pool's `workload`
WARPX_WORKLOAD = {"steps": 20, "particles": 2097152}   # ml/load_warpx.py: 20 steps, 2^21 particles
# Hardware names in the file names whose files do not record the CPU (WarpX): the platform as ml.load names it.
# 1660ti: the llama.cpp baseline on it records this CPU; the WarpX campaign there is threadripper-1660ti-cuda-sweep.
BASELINE_HARDWARE = {"1660ti": "AMD Ryzen Threadripper 1950X 16-Core Processor + CUDA device"}


def _llm_warpx_precision(hardware):
    """WarpX_PRECISION of the LLM configs for `hardware` (llm_baseline/*/warpx/*.json whose name contains it), for
    WarpX results that do not record their precision (baselines/warpx_local.py before --precision); "" if unclear."""
    found = {str(json.loads(f.read_text()).get("config", {}).get("WarpX_PRECISION", "DOUBLE")).lower()
             for f in (REPO / "llm_baseline").glob("*/warpx/*.json")
             if hardware.lower() in re.sub(r"[^a-z0-9]", "", f.stem.lower())}
    return found.pop() if len(found) == 1 else ""


def _baseline_platform(cpu, gpu, hardware):
    """Display name of the platform a comparison build ran on: from the recorded CPU (+ CUDA device), as
    ml.load.platform_name; where the CPU is not recorded by name (llama-bench on GB10: "CPU"), from the hardware
    name in the file name if it names exactly one platform."""
    if hardware in BASELINE_HARDWARE and cpu in ("", "CPU", "unknown CPU"):
        return short(BASELINE_HARDWARE[hardware])
    platform = short(f"{cpu} + CUDA device" if gpu else cpu)
    if platform in SHORT.values():
        return platform
    matches = [s for s in dict.fromkeys(SHORT.values()) if hardware.lower() in s.lower().replace(" ", "")]
    return matches[0] if len(matches) == 1 else platform


def _shown_path(f):
    return str(f.relative_to(REPO)) if f.is_relative_to(REPO) else str(f)


def measured_baselines(app, root=BASELINE_RESULTS):
    """One row per measured comparison build: platform, kind ("default" or "LLM"), source (file name label),
    variant ("nvcc": gcc + nvcc instead of the campaign toolchain; "single": single precision; "" = the build as
    documented / recommended, campaign toolchain), performance (campaign metric), file."""
    perf = APPS_LOAD[app].performance
    rows = []
    if app == "llama.cpp":
        for f in sorted([*root.glob("llama/llama_*.json"), *root.glob("llama_*.json")]):
            _, source, hardware, *variant = f.stem.split("_")
            tests = json.loads(f.read_text())
            if sorted([t["n_prompt"], t["n_gen"]] for t in tests) != LLAMA_TESTS:
                print(f"{f.name}: other workload than the campaigns → left out")
                continue
            gpu = "CUDA" in tests[0].get("backends", "") and tests[0].get("gpu_info")
            rows.append(dict(platform=_baseline_platform(tests[0]["cpu_info"], gpu, hardware), source=source,
                             variant="nvcc" if "nvcc" in variant else "", performance=perf(tests),
                             file=_shown_path(f)))
    elif app == "milc":
        for f in sorted((root / "milc").glob("milc_*_*/*/benchmark.json")):
            _, source, hardware = f.parent.parent.name.split("_", 2)
            single = "-single" in source
            source = source.replace("-single", "")
            host = json.loads((f.parent / "build.json").read_text()).get("host", {})
            rows.append(dict(platform=_baseline_platform(host.get("cpu", "unknown CPU"), host.get("gpu"), hardware),
                             source=source, variant="single" if single else "",
                             precision="single" if single else "double",   # PRECISION=1 / 2 (build.json)
                             performance=perf(json.loads(f.read_text())),
                             file=_shown_path(f)))
    elif app == "warpx":
        for f in sorted(root.glob("warpx/warpx_*_*.json")):
            # warpx_<source>_<hardware>[_single]: the precision suffix is not part of the hardware name
            # (warpx_official_1660ti_single.json; the precision itself is read from the file or the source)
            _, source, hardware = f.stem.split("_", 2)
            hardware = hardware.removesuffix("_single")
            result = json.loads(f.read_text())
            if any(result.get(k) != v for k, v in WARPX_WORKLOAD.items()):
                print(f"{f.name}: other workload than the campaigns → left out")
                continue
            official = source.startswith("official")
            precision = result.get("precision") or (
                ("single" if "-single" in source else "double") if official else _llm_warpx_precision(hardware))
            # variant = the precision where it is not that of the build as documented (double) / recommended
            recommended = "double" if official else _llm_warpx_precision(hardware) or precision
            rows.append(dict(platform=_baseline_platform("", result.get("device") == "cuda", hardware),
                             source=source.replace("-single", ""),
                             variant=precision if precision != recommended else "", precision=precision,
                             performance=perf([result]), file=_shown_path(f)))
    table = pd.DataFrame(rows, columns=["platform", "kind", "source", "variant", "precision", "performance", "file"])
    table["kind"] = np.where(table.source.str.startswith("official"), "default", "LLM")
    return table


def baseline_columns(measured):
    """Mean performance per platform of each comparison build, columns as in E.baselines: "default build (%)",
    "default build, nvcc (%)", "LLM build, single (%)", ... (in absolute units despite the name)."""
    name = (measured.kind.map({"default": "default build", "LLM": "LLM build"})
            + np.where(measured.variant != "", ", " + measured.variant, "") + " (%)")
    return measured.groupby([measured.platform, name]).performance.mean().unstack()


def baseline_names(measured):
    """{column of baseline_columns: display name}: the column without " (%)", plus the precision where its builds
    record one (WarpX) and the name does not state it, e.g. "default build, double", "LLM build, single"."""
    if measured.empty:
        return {}
    column = (measured.kind.map({"default": "default build", "LLM": "LLM build"})
              + np.where(measured.variant != "", ", " + measured.variant, "") + " (%)")
    names = {}
    for c, precision in measured.precision.fillna("").groupby(column):
        name = c.removesuffix(" (%)")
        values = set(precision) - {""}
        names[c] = f"{name}, {values.pop()}" if len(values) == 1 and not name.endswith(tuple(values)) else name
    return names


def raw_runs(app, path=None):
    # One row per measured run: benchmark noise (relative std), build + benchmark seconds, start time.
    rows = []
    for files in read_runs([path or DEFAULT_RESULTS[app]]):
        try:
            row = parse_run(files, app)
            build, bench = json.loads(files["build.json"]), json.loads(files["benchmark.json"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if row is None:
            continue
        if app == "llama.cpp":
            total = sum(float(t["avg_ns"]) for t in bench)
            noise = np.sqrt(sum(float(t["stddev_ns"]) ** 2 for t in bench)) / total
            start = min(t["test_time"] for t in bench)
        elif app == "warpx":   # one entry; noise over the timed repetitions of the evolve loop
            noise = bench[0]["stddev_evolve_seconds"] / bench[0]["avg_evolve_seconds"]
            start = build.get("run_timestamp_utc")
        elif app == "milc":    # one entry; noise over the timed trajectories
            noise = bench[0]["stddev_trajectory_seconds"] / bench[0]["avg_trajectory_seconds"]
            start = build.get("run_timestamp_utc")
        else:
            noise, start = bench["std"] / bench["mean"], build.get("run_timestamp_utc")
        seconds = (build.get("build_time_seconds") or np.nan) + (build.get("benchmark_wall_seconds") or np.nan)
        rows.append(dict(platform=short(row["platform"]), run_id=row["run_id"], performance=row["performance"],
                         noise=noise, seconds=seconds, start=pd.to_datetime(start, utc=True, errors="coerce")))
    return pd.DataFrame(rows)


def _pool_runs(pool, raw):
    """Match the runs underlying each pooled build to their raw measurements."""
    return (pool[["platform", "run_id"]].assign(run_id=pool.run_id.str.split(",")).explode("run_id")
            .reset_index().merge(raw, on=["platform", "run_id"], how="left"))


def attach_run_stats(pool, raw):
    """Per pool row: median build + benchmark seconds and noise of its runs, and the spread between repeats."""
    ids = _pool_runs(pool, raw)
    pool["seconds"] = ids.groupby("index").seconds.median()
    pool["noise"] = ids.groupby("index").noise.median()
    pool["repeat_cv"] = ids.groupby("index").performance.agg(lambda s: s.std() / s.mean() if s.count() > 1 else np.nan)
    return pool


def coverage(apps=APPS, budget=25):
    """Measured builds per platform (rows) and application (columns), as the simulation sees them."""
    counts = pd.DataFrame({APP_NAME[app]: load_pool(app).groupby("platform").size() for app in apps})
    return counts.fillna(0).astype(int).sort_index()


def expected_targets(approach, app, budget=25, training_apps=None):
    """The target platforms simulate_approaches.py picks for (approach, app): more than `budget` builds and
    something to pretrain on (approach 1: another platform of the app; 2: a training application on the same
    platform; 3: a training application on another platform)."""
    pool = load_pool(app)
    sizes = pool.groupby("platform_name").size()
    candidates = sizes.index[sizes > budget]
    if approach == "fixed-application":
        return sorted(short(p) for p in candidates if (pool.platform_name != p).any())
    training_apps = training_apps or [a for a in ["llama.cpp", "gromacs", "milc"] if a != app]
    names = set().union(*(set(load_pool(a).platform_name) for a in training_apps))
    if approach == "fixed-hardware":
        return sorted(short(p) for p in candidates if p in names)
    return sorted(short(p) for p in candidates if names - {p})


# ---------------------------------------------------------------------------------------------------------
# The measured builds alone (0-data-analysis.ipynb)
def analysis_pool(app):
    """load_pool with the noise and build time of every build (attach_run_stats)."""
    with quiet():
        raw = raw_runs(app)
    return attach_run_stats(load_pool(app), raw)


def spread_table(pool, default_build=None, app=None):
    """Per platform: spread of the builds (% of the best), noise, and whether the flags make a noticeable
    difference (median build further from the best than 2 × noise). Noise: relative std between repeated
    measurements of the same build where ≥ 5 builds were repeated, otherwise within one benchmark run.
    With `app`: the measured default and LLM builds (baselines/results/, measured_baselines) as well; the default
    build there takes precedence over `default_build` (a build looked up in the pool)."""
    default_perf = default_performance(pool, default_build)
    measured = baseline_columns(measured_baselines(app)) if app else pd.DataFrame()
    if "default build (%)" in measured:
        default_perf = measured["default build (%)"].dropna().combine_first(default_perf)
    by_platform = pool.groupby("platform")
    repeat_count = by_platform.repeat_cv.count()
    noise = (100 * by_platform.repeat_cv.median()).where(repeat_count >= 5, 100 * by_platform.noise.median())
    spread = pd.DataFrame({
        "builds": by_platform.size(),
        "median (%)": by_platform.pct.median(),
        "p10 (%)": by_platform.pct.quantile(0.1),
        "worst (%)": by_platform.pct.min(),
        "within 2 % of best": by_platform.pct.agg(lambda s: (s >= 98).mean()),
        "best vs median (+%)": 100 * (by_platform.performance.max() / by_platform.performance.median() - 1),
        "noise (%)": noise, "noise from": np.where(repeat_count >= 5, "repeats", "within run (lower bound)"),
        "default build (%)": 100 * default_perf.reindex(by_platform.size().index) / by_platform.performance.max(),
        **{c: 100 * measured[c].reindex(by_platform.size().index) / by_platform.performance.max()
           for c in measured if c != "default build (%)"},
    }).sort_values("median (%)")
    spread["noticeable"] = (100 - spread["median (%)"]) > 2 * spread["noise (%)"]
    return spread


def _flag_state(values):
    on = values.isin(["ON"]) | (values.str.startswith("-f") & ~values.str.startswith("-fno-"))
    off = values.isin(["OFF", "default"]) | values.str.startswith("-fno-")
    return on.where(on | off)   # NaN: not an on/off value


def flags_table(pool):
    """Per platform: how many on/off flags are on per build (number of builds per count). On/off flags: options
    with only ON/OFF or -fX/-fno-X values, counted per platform only where they vary there (fixed backends such
    as GGML_CUDA are left out); multi-valued options (-O, -march, …) are not counted."""
    rows = []
    for platform, builds in pool.groupby("platform"):
        states = pd.DataFrame({c.removeprefix(CFG): _flag_state(builds[c].astype(str)) for c in builds if c.startswith(CFG)})
        flags = [c for c in states if states[c].notna().all() and states[c].nunique() == 2]
        on = states[flags].sum(axis=1).astype(int)
        rows.append(on.value_counts().rename(platform).to_frame().T.assign(**{"on/off flags": len(flags),
                                                                              "mean on": on.mean()}))
    table = pd.concat(rows).fillna(0)
    counts = sorted(c for c in table if isinstance(c, (int, np.integer)))
    table = table[["on/off flags", "mean on", *counts]].astype({c: int for c in ["on/off flags", *counts]})
    table.columns.name = "flags on →"
    return table


def figure_spread(pools, spreads):
    """One panel per application, one row per platform: all builds (worst to best), 10–90 % and 25–75 % of the
    builds, median, the band within 2 × noise of the best and the default build. x-axis always 0–100 %."""
    apps = list(spreads)
    sizes = [len(spreads[app]) for app in apps]
    fig, axes = plt.subplots(len(apps), 1, figsize=(12, 0.5 * sum(sizes) + 1.0 * len(apps) + 1.2), sharex=True,
                             height_ratios=sizes, layout="constrained", squeeze=False)
    for ax, app in zip(axes[:, 0], apps):
        pool, spread = pools[app], spreads[app]
        order = spread.index.tolist()
        for i, p in enumerate(order):
            q = np.percentile(pool.pct[pool.platform == p], [0, 10, 25, 50, 75, 90, 100])
            noise = 2 * spread.loc[p, "noise (%)"]
            ax.add_patch(Rectangle((100 - noise, i - 0.36), noise, 0.72, color=NEUTRAL, alpha=0.6, lw=0, zorder=1))
            ax.hlines(i, q[0], q[6], color=SERIES[0], lw=9, alpha=0.12, zorder=2)
            ax.hlines(i, q[1], q[5], color=SERIES[0], lw=9, alpha=0.35, zorder=3)
            ax.hlines(i, q[2], q[4], color=SERIES[0], lw=9, zorder=4)
            ax.scatter(q[3], i, marker="|", s=300, color=INK, linewidth=2.4, zorder=5)
            if np.isfinite(spread.loc[p, "default build (%)"]):
                ax.scatter(spread.loc[p, "default build (%)"], i, marker="D", s=45, color=SURFACE, edgecolor=INK,
                           lw=1.5, zorder=6)
            ax.text(1.01, i, f"median {spread.loc[p, 'median (%)']:.1f} % · {spread.loc[p, 'within 2 % of best']:.0%} within 2 %",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=9.5, color=INK2)
        ax.set_yticks(range(len(order)), [f"{p} ({spread.loc[p, 'builds']})" for p in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.spines["left"].set_visible(False)
        style_axis(ax)
        ax.set_title(f"{APP_NAME[app]} ({len(pool)} builds)", loc="left", fontsize=12, weight="bold",
                     color=APP_COLOUR[app])
    ax = axes[-1, 0]
    ax.set_xlim(0, 100.5)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("measured build performance (% of the best build on that hardware)")
    handles = [Patch(color=SERIES[0], alpha=0.12, label="all builds (worst to best)"),
               Patch(color=SERIES[0], alpha=0.35, label="10–90 %"), Patch(color=SERIES[0], label="25–75 %"),
               Line2D([], [], ls="", marker="|", ms=14, mew=2.4, color=INK, label="median"),
               Patch(color=NEUTRAL, alpha=0.6, label="within 2 × noise of best")]
    if any(s["default build (%)"].notna().any() for s in spreads.values()):
        handles.append(Line2D([], [], ls="", marker="D", mfc=SURFACE, mec=INK, label="default build"))
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, fontsize=10)
    fig.suptitle("How much does the build matter per hardware?", x=0.01, ha="left", fontsize=15, weight="bold")
    plt.show()


def figure_measured_performance(pool, app):
    """Absolute performance of the individual measurements behind the training pool."""
    with quiet():
        raw = raw_runs(app)
    runs = _pool_runs(pool, raw).drop_duplicates(["platform", "run_id"]).dropna(subset=["performance"])
    by_platform = runs.groupby("platform").performance
    platforms = by_platform.median().sort_values().index
    platform_names = pool.drop_duplicates("platform").set_index("platform").platform_name
    colors = {"CPU": SERIES[0], "GPU": SERIES[1]}
    labels = []
    fig, ax = plt.subplots(figsize=(9.5, 4.2), layout="constrained")
    for x, platform in enumerate(platforms):
        performance = by_platform.get_group(platform)
        device = "GPU" if " + " in platform_names[platform] else "CPU"
        color = colors[device]
        ax.vlines(x, performance.min(), performance.max(), color=color, lw=7, alpha=0.15, zorder=2)
        ax.scatter(np.full(len(performance), x), performance, s=16, color=color,
                   edgecolor=SURFACE, lw=0.35, alpha=0.78, zorder=3)
        hardware = platform.split(" (", 1)[0]
        labels.append(f"{hardware}\n({device})")
    ax.set_xticks(range(len(platforms)), labels, fontsize=9)
    ax.set_xlim(-0.55, len(platforms) - 0.45)
    ax.margins(y=0.035)
    ax.set_xlabel("hardware platform")
    ax.set_ylabel(f"measured performance ({UNIT[app]})")
    ax.set_title(f"{APP_NAME[app]} Training Data Distribution by Platform", **TITLE_STYLE)
    style_axis(ax, "y")
    handles = [Line2D([], [], ls="", marker="o", color=color, mec=SURFACE, mew=0.35, label=f"{device} run")
               for device, color in colors.items()]
    handles.append(Patch(color=NEUTRAL, alpha=0.45, label="minimum to maximum"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    plt.show()


def figure_histograms(pool, spread, app):
    """Share of the builds per 1 % bin, x-axis always 0–100 %, one panel per platform."""
    order = spread.index.tolist()[::-1]
    cols = 2
    rows_ = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(13, 2.5 * rows_ + 1), layout="constrained", squeeze=False)
    for ax, p in zip(axes.flat, order):
        values = pool.pct[pool.platform == p]
        ax.hist(values, bins=np.linspace(0, 100, 101), weights=np.full(len(values), 100 / len(values)),
                color="#9ecbf2", rwidth=0.92)
        ax.set_xlim(0, 100)
        ax.axvline(values.median(), color=INK, ls=":", lw=2)
        if np.isfinite(spread.loc[p, "default build (%)"]):
            ax.axvline(spread.loc[p, "default build (%)"], color=BELOW, lw=2)
        ax.set_title(f"{p} ({len(values)} builds)", loc="left", fontsize=11, weight="bold")
        style_axis(ax, "y")
    label_bottom(axes, len(order), "% of the best build on that hardware")
    fig.supylabel("share of builds (%)", fontsize=11)
    handles = [Line2D([], [], color=INK, ls=":", lw=2, label="median")]
    if spread["default build (%)"].notna().any():
        handles.append(Line2D([], [], color=BELOW, lw=2, label="default build"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"{APP_NAME[app]}: distribution of measured build performance per hardware", fontsize=14, weight="bold")
    plt.show()


def figure_near_best(pool, spread, app, zoom=90):
    """Builds within 100 - zoom % of the best (bars: share of all builds), with the band within 2 × noise."""
    order = spread.index.tolist()[::-1]
    cols = 2
    rows_ = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(13, 2.3 * rows_ + 1), sharex=True, layout="constrained",
                             squeeze=False)
    for ax, p in zip(axes.flat, order):
        values = pool.pct[pool.platform == p]
        near = values[values >= zoom]
        ax.hist(near, bins=np.arange(zoom, 100.26, 0.25), weights=np.full(len(near), 100 / len(values)),
                color="#9ecbf2", rwidth=0.92)
        ax.axvspan(100 - 2 * spread.loc[p, "noise (%)"], 100, color=NEUTRAL, alpha=0.5, lw=0)
        if np.isfinite(spread.loc[p, "default build (%)"]):
            ax.axvline(spread.loc[p, "default build (%)"], color=BELOW, lw=2)
        ax.set_title(f"{p}: {len(near) / len(values):.0%} of {len(values)} builds within {100 - zoom} % of the best",
                     loc="left", fontsize=11, weight="bold")
        style_axis(ax, "y")
    label_bottom(axes, len(order), "% of the best build on that hardware")
    axes[0, 0].set_xlim(zoom, 100.1)
    fig.supylabel("share of all builds (%)", fontsize=11)
    handles = [Patch(color=NEUTRAL, alpha=0.5, label="within 2 × noise of best")]
    if spread["default build (%)"].notna().any():
        handles.append(Line2D([], [], color=BELOW, lw=2, label="default build"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"{APP_NAME[app]} near the best build: are the differences above the noise?", fontsize=14,
                 weight="bold")
    plt.show()


def excluded_llama_pools():
    """The archived NVCC GB10 campaigns and the Vulkan campaigns excluded from training."""
    nvcc_campaigns = ["gb10-subset500", "gb10-sweep", "gb10-sweep-extras",
                      "gb10-sweep-repeat", "gb10-sweep-repeat-extras"]
    before_nvcc_removal = "2e1d8d1b57cab8a434f91805da785c1df6aa4b7c"
    with TemporaryDirectory() as directory, quiet():
        archive = Path(directory) / "gb10-nvcc.zip"
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", "-o", str(archive),
                        before_nvcc_removal, *(f"llama/results/{name}" for name in nvcc_campaigns)], check=True)
        nvcc = load_table([archive], app="llama.cpp")
        vulkan = load_table([REPO / "llama" / "excluded-vulkan-data"], app="llama.cpp")
    return {("NVCC", "NVIDIA GB10"): nvcc, ("Vulkan", "Ryzen 7 5800X + Radeon RX 6600 XT"): vulkan}


def figure_llama_runtime_histograms(pools, *, title):
    """Relative performance and absolute pp512/tg128 runtime for each pool on one platform."""
    tokens = 512 + 128
    peak_by_platform = pd.concat(pools.values()).groupby("platform").performance.max()
    fig, axes = plt.subplots(len(pools), 1, figsize=(8.8, 6.2), sharex=True, layout="constrained", squeeze=False)
    title_style = dict(fontsize=11, weight="bold", color=INK)
    for ax, ((backend, hardware), pool) in zip(axes.flat, pools.items()):
        runtime = tokens / pool.performance
        reference = tokens / peak_by_platform.loc[pool.platform.iat[0]]
        mean, median = runtime.mean(), runtime.median()
        mean_pct, median_pct = 100 * reference / mean, 100 * reference / median
        performance_pct = 100 * (reference / runtime)
        ax.hist(performance_pct, bins=np.arange(101), weights=np.full(len(pool), 100 / len(pool)),
                color="#9ecbf2", rwidth=0.94)
        ax.axvline(mean_pct, color=INK, ls=":", lw=2)
        ax.axvline(median_pct, color="#b74b13", ls="--", lw=1.8)
        heading = HPacker(children=[
            TextArea(f"{backend}:", textprops={**title_style, "style": "italic"}),
            TextArea(f"{hardware} ({len(pool):,} builds)", textprops=title_style),
        ], align="baseline", pad=0, sep=4)
        ax.add_artist(AnnotationBbox(heading, (0, 1), xycoords="axes fraction", xybox=(0, 26),
                                     boxcoords="offset points", box_alignment=(0, 0), frameon=False, pad=0))
        ax.text(0, 1.035,
                f"Mean: {mean_pct:.1f}% ({mean:.3f} s)    Median: {median_pct:.1f}% ({median:.3f} s)"
                f"    Min: {runtime.min():.3f} s    Max: {runtime.max():.3f} s",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=INK2)
        style_axis(ax, "both")
    axes[-1, 0].set(xlim=(0, 100), xticks=np.arange(0, 101, 10),
                    xlabel="Performance (% of the best measured build on this hardware)")
    fig.supylabel("Measured builds in each bin (%)", fontsize=11)
    fig.suptitle(title, fontsize=14, weight="bold")
    fig.legend(axes[0, 0].lines, ["Mean runtime", "Median runtime"],
               loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    plt.show()


# ---------------------------------------------------------------------------------------------------------
# Sessions and ranking of one (approach, application)
def evaluate(approach, app, *, results=None, cold_results=None, budget=25, mode=None, top_n=10,
             one_per_historical=False, default_build=None, data=None, verbose=True, exclude_simulated_targets=()):
    """Load the sessions of one approach and application and rank every historical → local pair by AUC.

    results: run folders / ZIPs (default results_paths). cold_results: for approaches 2 and 3, where the cold
    starts are (default: the fixed-application run of the app); they do not depend on the approach, so the
    simulation runs them only once. exclude_simulated_targets lists target platform names to omit from replay
    results. Returns a namespace with every table the figures use.
    """
    log = print if verbose else (lambda *a, **k: None)
    results = results if results is not None else results_paths(approach, app)
    if not results:
        raise FileNotFoundError(f"no sessions for {approach} / {app}")
    pool = load_pool(app, data)
    timings = evaluation_tables(results, "timings")
    timings = timings[timings.application == app].copy()
    transfer = timings["transfer"].fillna("platform") if "transfer" in timings else pd.Series("platform", timings.index)
    timings = timings[transfer == TRANSFER[approach]]
    if approach != "fixed-application":
        if cold_results is None:
            cold_results = results_paths("fixed-application", app)
        try:
            cold = evaluation_tables(cold_results, "timings") if cold_results else None
        except FileNotFoundError:
            cold = None
        if cold is None:
            log(f"{APP_NAME[app]}: no cold starts (no fixed-application run) → only the expected random baseline")
        else:
            # cold starts of approach 1, on this approach's targets only
            cold = cold[(cold.application == app) & (cold.pretrained == "none")
                        & cold.platform.isin(timings.platform.unique())]
            timings = pd.concat([timings[timings.pretrained != "none"], cold], ignore_index=True)
    if timings.empty:
        raise FileNotFoundError(f"no {approach} sessions of {app} in {[str(p) for p in results]}")
    timings["platform"] = timings.platform.map(same_name_as_measured).map(short)
    timings["live"] = timings.groupby(KEY).pool_best_performance.transform(lambda s: s.isna().all())
    if mode is not None:
        timings = timings[timings.live == (mode == "live")]
    excluded_platforms = {short(same_name_as_measured(p)) for p in exclude_simulated_targets}
    timings = timings[timings.live | ~timings.platform.isin(excluded_platforms)]
    if timings.empty:
        raise FileNotFoundError(f"no {approach} sessions of {app} match the evaluation filters")
    timings = timings.sort_values(KEY + ["step"]).reset_index(drop=True)
    timings["model_seconds"] = timings[["next_sample_seconds", "refit_seconds", "prediction_seconds"]].fillna(0).sum(axis=1)

    sessions = timings[timings.step <= budget].groupby(KEY, sort=False).agg(
        live=("live", "first"), first=("step", "min"), last=("step", "max"),
        pool_best=("pool_best_performance", "first"), found=("best_observed_performance", "max"),
        init_seconds=("initialization_seconds", "first"), model_seconds=("model_seconds", "sum"),
        failed=("attempt_status", lambda s: int((s == "failed").sum()))).reset_index()
    if "trained_on" in timings:
        sessions = sessions.merge(timings.groupby(KEY).trained_on.first().reset_index(), on=KEY, how="left")
    else:
        sessions["trained_on"] = np.nan
    sessions["model_seconds"] += sessions.init_seconds.fillna(0)
    sessions["historical"] = sessions.pretrained.replace("none", COLD)
    sessions["local"] = sessions.model.map(local_family)
    # Start builds: simulated sessions record only the steps after them (first step = start builds + 1); live
    # sessions also record them (phase "startup", a failed one is replaced, so they can take more steps). The AUC
    # covers the steps after the planned start builds in both, so live and simulated AUC are the same measure.
    if "phase" in timings:
        startup = timings[(timings.phase == "startup") & (timings.attempt_status == "completed")].groupby(KEY).size()
        sessions["start builds"] = pd.MultiIndex.from_frame(sessions[KEY]).map(startup).to_numpy()
    else:
        sessions["start builds"] = np.nan
    sessions["start builds"] = sessions["start builds"].fillna(sessions["first"] - 1).astype(int)
    FIRST = int(sessions["start builds"].mode()[0]) + 1   # first step after the start builds
    STEPS = list(range(FIRST, budget + 1))

    # A historical model is fitted per run (e.g. the old refits run: other fits) and per seed (simulate_approaches
    # --historical-fits: fit i = seed i), so its sessions from different runs are separate repeats; cold starts
    # replay identically in every run and count once. "fit" = run folder name, so the same run given as ZIP and
    # as folder is still a duplicate.
    sessions["fit"] = np.where(sessions.historical == COLD, "",
                               sessions.run.map(lambda run: Path(run.split(":")[-1]).name))
    SAME = ["platform", *PAIR, "seed", "fit"]
    simulated = sessions[~sessions.live]
    duplicate = simulated.duplicated(SAME, keep=False).reindex(sessions.index, fill_value=False)
    if duplicate.any():
        spread_ = sessions[duplicate].groupby(SAME).found.agg(lambda s: s.max() / s.min() - 1)
        log(f"duplicate simulated sessions (twins / repeated runs): largest difference in the best build found {spread_.max():.2g}")
    dropped = {"fewer than BUDGET builds": sessions["last"] < budget,
               "other number of start builds": sessions["start builds"] != FIRST - 1,
               "duplicate simulated session": simulated.duplicated(SAME).reindex(sessions.index, fill_value=False)}
    for reason, mask in dropped.items():
        if mask.any():
            log(f"{APP_NAME[app]}: left out {mask.sum()} sessions: {reason}")
    sessions = sessions[~np.logical_or.reduce(list(dropped.values()))].reset_index(drop=True)
    if sessions.empty:
        raise FileNotFoundError(f"no complete {approach} sessions of {app} with {budget} builds")
    sessions["sid"] = sessions.index
    timings = timings.merge(sessions[KEY + ["sid"]], on=KEY)

    # Reference = 100 %: pool best (simulated) or best build known on that hardware (live)
    pool_best = pool.groupby("platform").performance.max()
    best_known = pd.concat([pool_best, sessions[sessions.live].groupby("platform").found.max()], axis=1).max(axis=1)
    sessions["reference"] = np.where(sessions.live, sessions.platform.map(best_known), sessions.pool_best)
    found = (timings.pivot_table(index="sid", columns="step", values="best_observed_performance", aggfunc="first")
             .reindex(index=sessions.sid).ffill(axis=1).reindex(columns=STEPS))  # best performance found so far
    best_pct = (100 * found.div(sessions.reference.to_numpy(), axis=0)).fillna(0)
    sessions["auc"] = best_pct.mean(axis=1).to_numpy()

    simulated_best = sessions[~sessions.live].groupby("platform").pool_best.first()
    off = simulated_best[(simulated_best / pool_best.reindex(simulated_best.index) - 1).abs().fillna(1) > 1e-6]
    if len(off):
        log(f"WARNING {APP_NAME[app]}: the measured builds are not the pool the simulation replayed on", list(off.index),
            "→ random baseline, distributions, default build and build times use the measured builds")

    PLATFORMS = sorted(sessions.platform.unique())
    E = SimpleNamespace(approach=approach, app=app, unit=UNIT[app], budget=budget, pool=pool, timings=timings,
                        sessions=sessions, found=found, best_pct=best_pct, FIRST=FIRST, STEPS=STEPS,
                        PLATFORMS=PLATFORMS, results=results, top_n=top_n,
                        ON_PLATFORMS=f"{len(PLATFORMS)} platform" + ("s" if len(PLATFORMS) != 1 else ""))
    E.trained_on = (sessions[sessions.historical != COLD].groupby("platform").trained_on.first()
                    .reindex(PLATFORMS))
    E.expected = ([p for p in expected_targets(approach, app, budget) if p not in excluded_platforms]
                  if not sessions.live.all() else PLATFORMS)
    E.missing = [p for p in E.expected if p not in PLATFORMS]
    if E.missing and not sessions.live.all():
        log(f"{APP_NAME[app]}: {len(E.missing)} of {len(E.expected)} targets have no sessions yet: {', '.join(E.missing)}")

    _baselines(E, default_build)
    _rank(E, one_per_historical)
    return E


def _baselines(E, default_build):
    pool, sessions = E.pool, E.sessions
    E.random_curve = pd.DataFrame({p: 100 * expected_best(pool.performance[pool.platform == p], E.STEPS)
                                   / sessions.reference[sessions.platform == p].max() for p in E.PLATFORMS
                                   if (pool.platform == p).any()}, index=E.STEPS).T
    E.random_auc = E.random_curve.mean(axis=1)
    E.reference = sessions.groupby("platform").reference.max()
    E.median_perf = pool.groupby("platform").performance.median()
    # Default build: the measured documented build (baselines/results/) where there is one, else DEFAULT_BUILD
    # looked up in the pool. LLM build: the measured LLM recommendation.
    E.measured = measured_baselines(E.app)
    E.baseline_names = baseline_names(E.measured)
    measured = baseline_columns(E.measured)
    measured = measured.reindex(columns=list(dict.fromkeys(["default build (%)", "LLM build (%)", *sorted(measured)])))
    E.default_perf = measured["default build (%)"].dropna().combine_first(default_performance(pool, default_build))
    E.llm_perf = measured["LLM build (%)"].dropna()
    E.baselines = pd.DataFrame({"random AUC": E.random_auc,
                                "median build (%)": 100 * E.median_perf / E.reference,
                                "default build (%)": 100 * E.default_perf / E.reference,
                                "LLM build (%)": 100 * E.llm_perf / E.reference,
                                **{c: 100 * measured[c].dropna() / E.reference for c in measured
                                   if c not in ("default build (%)", "LLM build (%)")}}).reindex(E.PLATFORMS)
    E.baselines = E.baselines.dropna(axis=1, how="all").reindex(columns=[c for c in E.baselines if c in (
        "random AUC", "median build (%)", "default build (%)", "LLM build (%)") or E.baselines[c].notna().any()])
    if E.measured.empty:
        notes = [f"no measured default or LLM build of {APP_NAME[E.app]} in baselines/results/"
                 + (" (DEFAULT_BUILD looked up in the pool instead)" if E.default_perf.size else "")]
    else:
        notes = []
    notes += [f"{name}: not measured on {', '.join(E.baselines.index[E.baselines[column].isna()])}"
             for name, column in (("default build", "default build (%)"), ("LLM build", "LLM build (%)"))
             if E.baselines[column].isna().any() and not E.measured.empty]
    elsewhere = sorted(set(E.measured.platform) - set(E.PLATFORMS))
    if elsewhere:
        notes.append(f"measured, but no sessions there: {', '.join(elsewhere)}")
    E.default_note = "\n".join(notes)


def _rank(E, one_per_historical):
    sessions, best_pct, PLATFORMS = E.sessions, E.best_pct, E.PLATFORMS
    sessions["delta"] = sessions.auc - sessions.platform.map(E.random_auc)
    E.BEST_AT = [f"best@{n}" for n in dict.fromkeys([5, 10, E.budget]) if n in E.STEPS]
    for name in E.BEST_AT:
        sessions[name] = best_pct[int(name.split("@")[1])].to_numpy()
    cell = sessions.groupby([*PAIR, "platform"])[["auc", "delta", *E.BEST_AT]].mean()
    sessions["rep"] = sessions.sort_values(["seed", "run"]).groupby([*PAIR, "platform"]).cumcount()
    sessions["dev"] = sessions.auc - sessions.groupby([*PAIR, "platform"]).auc.transform("mean")
    rep_dev = sessions.groupby([*PAIR, "rep"]).dev.mean()

    ranking = cell.groupby(PAIR).mean()
    ranking["low"] = ranking.auc + rep_dev.groupby(PAIR).min()
    ranking["high"] = ranking.auc + rep_dev.groupby(PAIR).max()
    ranking["platforms"] = cell.groupby(PAIR).size()
    ranking["seeds"] = sessions.groupby(PAIR).rep.nunique()
    ranking["model s / session"] = sessions.groupby(PAIR).model_seconds.mean()
    # Fit 0 is the live fit (all runs); fits >= 1 are refits on a share of the history (simulate_approaches)
    fit0 = sessions[(sessions.historical != COLD) & (sessions.seed == 0)]
    ranking["AUC fit 0"] = fit0.groupby([*PAIR, "platform"]).auc.mean().groupby(PAIR).mean()
    # Spread over targets: the worst target and how many targets beat random
    ranking["worst Δ"] = cell.delta.groupby(PAIR).min()
    ranking["targets > random"] = cell.delta.gt(0).groupby(PAIR).sum()
    ranking = ranking.sort_values("auc", ascending=False)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    # Rank per seed (repeat): pairs ranked by the AUC of that repeat alone. A pair without that repeat (e.g. cold
    # starts with fewer seeds) competes with its mean AUC, so ranks stay comparable; its own list is shorter.
    rep_auc = (ranking.auc + rep_dev).unstack("rep").reindex(ranking.index)
    rep_rank = rep_auc.fillna(rep_auc.mean(axis=1), axis=0).rank(ascending=False, method="min").where(rep_auc.notna())
    ranking["rank per seed"] = rep_rank.apply(lambda row: ", ".join(str(int(r)) for r in row.dropna()), axis=1)
    ranking["average rank"] = rep_rank.mean(axis=1)

    # 95 % bootstrap interval over hardware (resampling the platforms, 2000×) of Δ vs random, drawn around the AUC
    E.delta_by_platform = cell.delta.unstack("platform").reindex(index=ranking.index, columns=PLATFORMS)
    draws = np.random.default_rng(0).integers(0, len(PLATFORMS), size=(2000, len(PLATFORMS)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows (pairs without a random baseline) stay NaN
        E.boot = np.stack([np.nanmean(E.delta_by_platform.to_numpy()[:, d], axis=1) for d in draws])
        # Same draws for the AUC itself: figure 9 ranks pairs by it
        auc_by_platform = cell.auc.unstack("platform").reindex(index=ranking.index, columns=PLATFORMS)
        E.boot_auc = np.stack([np.nanmean(auc_by_platform.to_numpy()[:, d], axis=1) for d in draws])
        ranking["AUC low"], ranking["AUC high"] = (np.nanpercentile(E.boot_auc, 2.5, axis=0),
                                                   np.nanpercentile(E.boot_auc, 97.5, axis=0))
        ranking["Δ low"], ranking["Δ high"] = np.nanpercentile(E.boot, 2.5, axis=0), np.nanpercentile(E.boot, 97.5, axis=0)

    candidates = ranking.drop(index=[RANDOM_PAIR], errors="ignore")
    if one_per_historical:
        candidates = candidates.groupby(level="historical", sort=False).head(1)
    E.cell, E.ranking, E.candidates = cell, ranking, candidates
    E.TOP = candidates.head(E.top_n).index.tolist()
    E.RANDOM_AUC = E.random_auc.reindex(PLATFORMS).mean()
    # Means over hardware, drawn in the figures next to the AUC (also a mean over hardware): only when measured on
    # every platform, else NaN (a mean over some platforms would not compare); per platform: baseline_comparison.
    E.DEFAULT_PCT, E.LLM_PCT = (E.baselines[c].mean() if E.baselines[c].notna().all() else np.nan
                                for c in ("default build (%)", "LLM build (%)"))
    # Every measured comparison build (variants too), named with its precision where known (WarpX): {name: (%, style)}
    E.BASELINE_LINES = {name: (E.baselines[c].mean(), style) for c, (name, style) in _baseline_builds(E).items()
                        if E.baselines[c].notna().all()}
    E.STYLE = line_styles(E.TOP)
    E.hist_order = list(dict.fromkeys(h for h, _ in E.TOP))
    E.local_order = list(dict.fromkeys(l for _, l in E.TOP))


def overview(E, unit_column=False):
    """Sessions per target platform (unit_column: the unit in its own column, for tables over applications)."""
    s = E.sessions
    best = E.pool.groupby("platform").performance.max()
    table = pd.DataFrame({
        "builds": E.pool.groupby("platform").size(),
        **({"best": best, "unit": E.unit} if unit_column else {f"best ({E.unit})": best}),
        "trained on": E.trained_on,
        "simulated sessions": s[~s.live].groupby("platform").size(),
        "live sessions": s[s.live].groupby("platform").size(),
        "pairs": s.groupby("platform")[PAIR].apply(lambda f: len(f.drop_duplicates())),
        "seeds / fits": s.groupby(["platform", *PAIR]).size().groupby("platform").max(),
    }).reindex(E.PLATFORMS)
    table = table.fillna({"simulated sessions": 0, "live sessions": 0, "pairs": 0, "seeds / fits": 0}).astype(
        {"simulated sessions": int, "live sessions": int, "pairs": int, "seeds / fits": int})
    if E.approach == "fixed-application" or table["trained on"].isna().all():
        table = table.drop(columns="trained on")
    return table


def ranking_table(E, columns=None):
    table = E.ranking[columns or ["rank", "rank per seed", "average rank", "auc", *E.BEST_AT, "low", "high", "delta",
                                  "Δ low", "Δ high", "worst Δ", "targets > random", "platforms", "seeds",
                                  "model s / session"]].rename(
        columns={"auc": "AUC", "low": "AUC seed min", "high": "AUC seed max", "delta": "Δ vs random",
                 "Δ low": "Δ 95 % low", "Δ high": "Δ 95 % high"})
    return scrollable(table.style.format(precision=2).apply(
        lambda row: ["font-weight: bold" if row.name in E.TOP else ""] * len(row), axis=1))


def scrollable(styler, rows=20):
    """The table in a box about `rows` rows high that scrolls, with the column headers kept on top."""
    styler = styler.set_sticky(axis="columns")
    height = 32 * rows + 30 * styler.data.columns.nlevels + 50
    return HTML(f'<div style="max-height: {height}px; overflow-y: auto;">{styler.to_html()}</div>')


def curve(E, mask):
    frame = E.best_pct[mask.to_numpy()]
    return frame.groupby(E.sessions.platform[mask].to_numpy()).mean().mean()


def pair_mask(E, pair):
    return (E.sessions.historical == pair[0]) & (E.sessions.local == pair[1])


# ---------------------------------------------------------------------------------------------------------
# Figures of one (approach, application)
def figure_ranking(E):
    """Figure 4: AUC of all pairs (top pairs highlighted)."""
    ranking, TOP = E.ranking, E.TOP
    rows = ranking.index.tolist()
    y = {pair: len(rows) - 1 - i for i, pair in enumerate(rows)}
    kind = {pair: "top" if pair in TOP else "random" if pair == RANDOM_PAIR else "cold" if pair[0] == COLD else "other"
            for pair in rows}
    colour = {"top": ACCENT, "random": INK, "cold": OTHER, "other": OTHER}
    fig, ax = plt.subplots(figsize=(11, 0.165 * len(rows) + 2.2), layout="constrained")
    for pair in rows:
        r = ranking.loc[pair]
        ax.hlines(y[pair], r["AUC low"], r["AUC high"], color=colour[kind[pair]], lw=1.1, zorder=2)
        ax.hlines(y[pair], r.low, r.high, color=colour[kind[pair]], lw=4.5, alpha=0.35, zorder=3)
        filled = kind[pair] != "cold"
        ax.scatter(r.auc, y[pair], s=34, marker="D" if kind[pair] == "random" else "o", zorder=4,
                   color=colour[kind[pair]] if filled else SURFACE,
                   edgecolor=colour[kind[pair]] if not filled else SURFACE, linewidth=1.3)
    ax.axvline(E.RANDOM_AUC, color=INK2, ls="--", lw=1.6)
    for value, style in E.BASELINE_LINES.values():
        ax.axvline(value, lw=1.7, **style)
    ax.set_yticks([y[p] for p in rows], [f"{int(ranking.loc[p, 'rank'])}. {label(p)}" for p in rows], fontsize=8)
    for tick, pair in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if kind[pair] in ("top", "random") else MUTED)
        tick.set_fontweight("bold" if kind[pair] == "top" else "normal")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.spines["left"].set_visible(False)
    style_axis(ax)
    ax.xaxis.set_tick_params(labeltop=True)
    ax.set_xlabel("AUC (mean best build so far, % of reference)")
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=ACCENT, label=f"top {len(TOP)}"),
               Line2D([], [], ls="", marker="o", ms=6, color=OTHER, label="other pairs"),
               Line2D([], [], ls="", marker="o", ms=6, mfc=SURFACE, mec=OTHER, label="cold start"),
               Line2D([], [], color=ACCENT, lw=4.5, alpha=0.35, label="range over seeds / fits"),
               Line2D([], [], color=ACCENT, lw=1.1, label="95 % bootstrap over platforms"),
               Line2D([], [], color=INK2, ls="--", lw=1.6, label=f"random, expected ({E.RANDOM_AUC:.1f})")]
    handles += [Line2D([], [], lw=1.7, label=f"{name} ({value:.1f})", **style)
                for name, (value, style) in E.BASELINE_LINES.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    ax.set_title(f"{APP_NAME[E.app]}: AUC of all {len(rows)} pairs, mean over {E.ON_PLATFORMS}", **TITLE_STYLE)
    plt.show()


def _draw_curves(E, ax, gap, pairs, styles, numbered=True):
    random_line = E.random_curve.reindex(E.PLATFORMS).mean()
    cold_locals = [l for l in E.sessions.local[E.sessions.historical == COLD].unique() if l != "random"]
    cold = pd.DataFrame({l: curve(E, pair_mask(E, (COLD, l))) for l in cold_locals}).T
    if len(cold):
        ax.fill_between(E.STEPS, cold.min(), cold.max(), color=NEUTRAL, alpha=0.45, lw=0,
                        label=f"cold start (range over {len(cold)} local models)")
    ax.plot(E.STEPS, random_line, color=INK2, ls="--", lw=2, label="random (expected)")
    for name, (value, style) in E.BASELINE_LINES.items():
        ax.axhline(value, lw=1.9, label=name, **style)
    lowest = [random_line.min(), cold.min().min() if len(cold) else np.nan,
              *(value for value, _ in E.BASELINE_LINES.values())]
    for rank, pair in enumerate(pairs, 1):
        if not pair_mask(E, pair).any():
            continue
        values = curve(E, pair_mask(E, pair))
        style = dict(**styles[pair], lw=2.2)
        ax.plot(E.STEPS, values, label=f"{rank}. {label(pair)}" if numbered else label(pair), **style)
        if gap is not None:
            gap.plot(E.STEPS, values - random_line, **style)
        lowest.append(values.min())
    ax.set_ylim(max(np.floor(np.nanmin(lowest) - 0.5), 0) if np.isfinite(lowest).any() else 0, 100.3)
    for a in (ax, gap) if gap is not None else (ax,):
        style_axis(a, "y")
        a.set_xlim(E.STEPS[0], E.STEPS[-1])
        a.set_xticks([E.STEPS[0], *range(5, E.budget + 1, 5)])


def figure_curves(E, pairs=None):
    """Figure 5: best build found so far, top pairs vs. random, cold start and default build."""
    pairs = pairs or E.TOP
    fig, (top, gap) = plt.subplots(2, 1, figsize=(12, 9), sharex=True, layout="constrained",
                                   gridspec_kw=dict(height_ratios=[2.2, 1]))
    _draw_curves(E, top, gap, pairs, line_styles(pairs))
    gap.axhline(0, color=INK2, ls="--", lw=1.5)
    top.set_ylabel("best build so far (% of reference)")
    gap.set_ylabel("minus random (pp)")
    gap.set_xlabel("builds measured")
    fig.legend(*top.get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=9.5)
    top.set_title(f"{APP_NAME[E.app]}: best build found so far, top {len(pairs)} pairs (mean over {E.ON_PLATFORMS})",
                  **TITLE_STYLE)
    plt.show()


BASELINE_STYLES = {"default build": dict(color=INK, ls=":"), "LLM build": dict(color=SERIES[0], ls="-.")}


def _baseline_builds(E):
    """{column of E.baselines: (name, line style)} of the comparison builds; variants (", nvcc", ", single") are
    drawn lighter in the style of their kind."""
    builds = {}
    for c in E.baselines:
        name = getattr(E, "baseline_names", {}).get(c, c.removesuffix(" (%)"))
        kind = name.split(",")[0]
        if kind in BASELINE_STYLES:
            style = dict(BASELINE_STYLES[kind], **({"color": MUTED if kind == "default build" else SERIES[4]}
                                                    if "," in c else {}))
            builds[c] = (name, style)
    return builds


def _platform_curve(E, pair, platform):
    mask = (pair_mask(E, pair) & (E.sessions.platform == platform)).to_numpy()
    return E.best_pct[mask].mean() if mask.any() else pd.Series(np.nan, index=E.STEPS)


def _builds_to_reach(values, target):
    """First step (builds measured, start builds included) at which the curve reaches `target`; NaN if never."""
    reached = values.index[values >= target] if np.isfinite(target) else []
    return reached[0] if len(reached) else np.nan


def baseline_comparison(E, pair=None):
    """Per platform: the measured default and LLM builds (% of reference) next to random and the top pair (or
    `pair`): its AUC, best build after 5 / 10 / BUDGET builds, and after how many builds it reaches each build."""
    pair = pair or E.TOP[0]
    BUILDS = _baseline_builds(E)
    builds = list(BUILDS)
    rows = []
    for p in E.PLATFORMS:
        top, random_line = _platform_curve(E, pair, p), E.random_curve.loc[p] if p in E.random_curve.index else None
        row = {BUILDS[c][0]: E.baselines.loc[p, c] for c in builds}
        row |= {"random AUC": E.random_auc.get(p, np.nan),
                f"random best@{E.budget}": random_line[E.budget] if random_line is not None else np.nan,
                "top pair AUC": top.mean() if top.notna().any() else np.nan,
                **{f"top pair {n}": top[int(n.split("@")[1])] for n in E.BEST_AT}}
        for c in builds:
            name = BUILDS[c][0]
            row[f"top pair: builds to reach {name}"] = _builds_to_reach(top, row[name])
            row[f"random: builds to reach {name}"] = (_builds_to_reach(random_line, row[name])
                                                      if random_line is not None else np.nan)
        rows.append({"platform": p, **row})
    table = pd.DataFrame(rows).set_index("platform").T
    display(Markdown(f"Top pair: `{label(pair)}` · builds to reach: first step (start builds included) at which "
                     f"the best build so far reaches that build, mean over seeds; – = not within {E.budget} builds "
                     "or not measured"))
    reach = [r for r in table.index if "builds to reach" in r]
    return table.style.format(precision=2, na_rep="–").format("{:.0f}", subset=pd.IndexSlice[reach, :], na_rep="–")


def figure_baselines(E, pair=None):
    """Figure 3b: per platform with a measured default or LLM build, best build so far of the top pair (or `pair`)
    and random against those builds."""
    pair = pair or E.TOP[0]
    BUILDS = _baseline_builds(E)
    builds = list(BUILDS)
    platforms = [p for p in E.PLATFORMS if E.baselines.loc[p, builds].notna().any()]
    if not platforms:
        print("no measured default or LLM build on the platforms of these sessions")
        return
    cols = min(len(platforms), 2)
    rows_ = int(np.ceil(len(platforms) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(6.2 * cols, 3.9 * rows_), squeeze=False, sharex=True,
                             layout="constrained")
    for ax, p in zip(axes.flat, platforms):
        top = _platform_curve(E, pair, p)
        lowest = [top.min()]
        if p in E.random_curve.index:
            ax.plot(E.STEPS, E.random_curve.loc[p], color=INK2, ls="--", lw=2, label="random (expected)")
            lowest.append(E.random_curve.loc[p].min())
        ax.plot(E.STEPS, top, color=ACCENT, lw=2.4, label=f"top pair: {label(pair)}")
        for c in builds:
            value = E.baselines.loc[p, c]
            if np.isfinite(value):
                name, style = BUILDS[c]
                ax.axhline(value, lw=1.9, label=name, **style)
                lowest.append(value)
        ax.set_ylim(max(np.floor(np.nanmin(lowest) - 0.5), 0), max(100.3, np.nanmax(lowest + [top.max()]) + 0.3))
        ax.set_xlim(E.STEPS[0], E.STEPS[-1])
        ax.set_xticks([E.STEPS[0], *range(5, E.budget + 1, 5)])
        style_axis(ax, "y")
        ax.set_title(p, loc="left", fontsize=12, fontweight="bold")
    for ax in axes.flat[len(platforms):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("builds measured")
    for ax in axes[:, 0]:
        ax.set_ylabel("best build so far (% of reference)")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f"{APP_NAME[E.app]}: active sampling vs. the default and LLM builds", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    plt.show()


def figure_grid(ranking, top, random_auc, title, value="auc"):
    """Figure 6: historical × local heatmap of `value` (AUC or average AUC)."""
    grid = ranking[value].unstack("local")
    warm_rows = grid.drop(index=COLD, errors="ignore")
    grid = grid.reindex(index=warm_rows.mean(axis=1).sort_values(ascending=False).index.tolist()
                        + ([COLD] if COLD in grid.index else []))
    grid = grid[grid.mean().sort_values(ascending=False).index]
    lo, hi = np.floor(np.nanpercentile(grid, 3)), np.ceil(np.nanmax(grid.to_numpy()))
    if hi <= lo:
        lo, hi = lo - 1, hi + 1
    fig, ax = plt.subplots(figsize=(max(10, 0.62 * grid.shape[1] + 4.2), 0.36 * grid.shape[0] + 3.2),
                           layout="constrained")
    image = ax.imshow(grid.to_numpy(float), cmap=BLUES, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
    for i, historical in enumerate(grid.index):
        for j, local in enumerate(grid.columns):
            v = grid.iat[i, j]
            is_top = (historical, local) in top
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5 if is_top else 7,
                        weight="bold" if is_top else "normal", color="white" if v > lo + 0.55 * (hi - lo) else INK)
            if is_top:
                ax.add_patch(Rectangle((j - 0.42, i - 0.40), 0.84, 0.80, fill=False, ec=SURFACE, lw=2.2))
    if COLD in grid.index:
        ax.axhline(len(grid) - 1.5, color=SURFACE, lw=3)
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(grid.shape[0]), grid.index, fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set(xlabel="local (active sampling) model", ylabel="historical (pretrained) model")
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.45, aspect=40, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label(f"AUC (% of reference); black line = random ({random_auc:.1f})", fontsize=10)
    if lo <= random_auc <= hi:
        bar.ax.axvline(random_auc, color=INK, lw=1.8)
    ax.set_title(title, **TITLE_STYLE)
    plt.show()


def figure_local_models(ranking, random_auc, default_pct=np.nan, title="AUC per local (active sampling) model",
                        value="auc", delta="delta", llm_pct=np.nan, baselines=None):
    """Figure 7: AUC per local model, every historical model as a dot, cold start as a diamond."""
    warm = ranking.drop(index=COLD, level="historical", errors="ignore").reset_index()
    if not len(warm):
        print("no pairs with a historical model")
        return
    order = warm.groupby("local")[value].mean().sort_values().index
    row = {name: i for i, name in enumerate(order)}
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(order) + 2), layout="constrained")
    above = warm[delta] > 0
    for points, color, name in ((warm[above], SERIES[0], "above random"), (warm[~above], BELOW, "at or below random")):
        ax.scatter(points[value], points.local.map(row), s=55, color=color, alpha=0.7, edgecolor=SURFACE,
                   linewidth=1, zorder=3, label=f"with a historical model, {name}")
    mean = warm.groupby("local")[value].mean()
    ax.scatter(mean, mean.index.map(row), marker="|", s=420, color=INK, linewidth=2.6, zorder=4, label="mean")
    cold_points = (ranking.loc[COLD].reindex(order)[value].dropna() if COLD in ranking.index.get_level_values(0)
                   else pd.Series(dtype=float))
    ax.scatter(cold_points, cold_points.index.map(row), marker="D", s=46, color=SURFACE, edgecolor=INK2,
               linewidth=1.5, zorder=5, label="cold start")
    ax.axvline(random_auc, color=INK2, ls="--", lw=1.6, label=f"random ({random_auc:.1f})")
    if baselines is not None:   # E.BASELINE_LINES: every comparison build, with its precision where known
        for name, (pct, style) in baselines.items():
            ax.axvline(pct, lw=1.7, label=f"{name} ({pct:.1f})", **style)
    else:
        if np.isfinite(default_pct):
            ax.axvline(default_pct, color=INK, ls=":", lw=1.8, label=f"default build ({default_pct:.1f})")
        if np.isfinite(llm_pct):
            ax.axvline(llm_pct, color=INK, ls="-.", lw=1.6, label=f"LLM build ({llm_pct:.1f})")
    counts = above.groupby(warm.local).agg(["sum", "size"]).reindex(order)
    ax.text(1.04, 1.01, "beat random", transform=ax.transAxes, ha="center", va="bottom", fontsize=10, weight="bold")
    for name, (k, n) in counts.iterrows():
        ax.text(1.04, row[name], f"{k}/{n}", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=10)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.spines["left"].set_visible(False)
    style_axis(ax)
    ax.set_xlabel("AUC (% of reference)")
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    ax.set_title(title, **TITLE_STYLE)
    plt.show()


def _delta_heatmap(grid, row_labels, column_labels, title, separators=(), rotation=30):
    limit = max(1.0, np.ceil(np.nanmax(np.abs(grid.to_numpy(float)), initial=0)))
    fig, ax = plt.subplots(figsize=(0.9 * grid.shape[1] + 5.5, 0.42 * grid.shape[0] + 2.2), layout="constrained")
    image = ax.imshow(grid.to_numpy(float), cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(v) > 0.6 * limit else INK)
    for x in separators:
        ax.axvline(x - 0.5, color=SURFACE, lw=4)
    ax.set_xticks(range(grid.shape[1]), column_labels, rotation=rotation, ha="right" if rotation < 90 else "center",
                  fontsize=9)
    ax.set_yticks(range(grid.shape[0]), row_labels, fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.01)
    bar.outline.set_visible(False)
    bar.set_label("Δ AUC vs random (pp)")
    ax.set_title(title, **TITLE_STYLE)
    plt.show()


def figure_platforms(E):
    """Figure 8: Δ AUC vs random per platform for the top pairs (and the random sessions as a check)."""
    rows = E.TOP + ([RANDOM_PAIR] if RANDOM_PAIR in E.ranking.index else [])
    grid = E.cell.delta.unstack("platform").reindex(index=rows, columns=E.PLATFORMS)
    labels = [f"{i}. {label(p)}" if p in E.TOP else label(p) for i, p in enumerate(rows, 1)]
    _delta_heatmap(grid, labels, E.PLATFORMS, f"{APP_NAME[E.app]}: Δ AUC vs. random per platform")


def figure_certainty(E, shown=15):
    """Figure 9: bootstrap interval of Δ vs random and how often a pair lands in the top list."""
    ranking, TOP_N = E.ranking, E.top_n
    is_candidate = np.array([p in E.candidates.index for p in ranking.index])
    ranks = np.where(is_candidate, np.nan_to_num(E.boot_auc, nan=-np.inf), -np.inf).argsort(axis=1)[:, ::-1].argsort(axis=1)
    certainty = pd.DataFrame({"Δ vs random": E.delta_by_platform.mean(axis=1),
                              "ci low": np.nanpercentile(E.boot, 2.5, axis=0),
                              "ci high": np.nanpercentile(E.boot, 97.5, axis=0),
                              f"P(top {TOP_N})": (ranks < TOP_N).mean(axis=0),
                              "platforms > 0": (E.delta_by_platform > 0).sum(axis=1)}, index=ranking.index)
    _certainty_plot(certainty, ranking, E.TOP, TOP_N, len(E.PLATFORMS), f"mean over {E.ON_PLATFORMS}", shown,
                    "platforms > 0")


def _certainty_plot(certainty, ranking, top, top_n, n_targets, over, shown, count_column):
    shown = ranking.index[:shown].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(shown) + 1.8), layout="constrained")
    ax.axvline(0, color=INK2, ls="--", lw=1.4, label="random (expected)")
    for i, pair in enumerate(shown):
        c = certainty.loc[pair]
        color = ACCENT if pair in top else OTHER
        ax.hlines(i, c["ci low"], c["ci high"], color=color, lw=3, alpha=0.45)
        ax.scatter(c["Δ vs random"], i, s=48, color=color, edgecolor=SURFACE, linewidth=1.4, zorder=4)
        ax.text(1.01, i, f"P(top {top_n}) {c[f'P(top {top_n})']:.2f} · {int(c[count_column])}/{n_targets} > 0",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(shown)), [f"{int(ranking.loc[p, 'rank'])}. {label(p)}" for p in shown], fontsize=9)
    for tick, pair in zip(ax.get_yticklabels(), shown):
        tick.set_fontweight("bold" if pair in top else "normal")
    ax.spines["left"].set_visible(False)
    style_axis(ax)
    ax.set_xlabel(f"Δ AUC vs random (pp), {over}; line = 95 % bootstrap interval")
    ax.set_title("How certain is the ranking?", **TITLE_STYLE)
    plt.show()


def figure_model_time(ranking, top, random_auc, value="auc", title="Model time vs. AUC"):
    """Figure 10: model time per session vs AUC."""
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    others = ranking.drop(index=top)
    ax.scatter(others["model s / session"], others[value], s=26, color=OTHER, alpha=0.8, edgecolor=SURFACE, lw=0.8,
               label="other pairs", zorder=2)
    tops = ranking.loc[top]
    ax.scatter(tops["model s / session"], tops[value], s=60, color=ACCENT, edgecolor=SURFACE, lw=1.4,
               label=f"top {len(top)}", zorder=4)
    for rank, pair in enumerate(top, 1):
        ax.annotate(str(rank), (tops.loc[pair, "model s / session"], tops.loc[pair, value]), xytext=(5, 3),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.axhline(random_auc, color=INK2, ls="--", lw=1.5, label="random (expected)")
    ax.set_xscale("log")
    style_axis(ax, "both")
    ax.set(xlabel="model time per session (s, mean; log scale)", ylabel="AUC (% of reference)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(title, **TITLE_STYLE)
    plt.show()


# ---------------------------------------------------------------------------------------------------------
# Live only: tuning time vs gain
def tuning_payoff(E, raw):
    """Tuning time (build + benchmark + model time) and gain vs the default (or median) build, per hardware,
    for the best pair and random."""
    pool, timings, sessions, STEPS = attach_run_stats(E.pool, raw), E.timings, E.sessions, E.STEPS

    def gap_seconds(frame):
        gaps = frame.start.sort_values().diff().dt.total_seconds()
        return gaps[(gaps > 0) & (gaps < 3 * 3600)].median()

    step_seconds = pool.groupby("platform").seconds.median()
    estimated = step_seconds.isna()
    step_seconds = step_seconds.fillna(pd.Series({p: gap_seconds(f) for p, f in raw.groupby("platform")}, dtype=float))
    if estimated.any():
        print("no recorded build times on", list(step_seconds.index[estimated]),
              "→ step time estimated from the gaps between consecutive benchmarks")
    lookup = {}
    for p, rows in pool.groupby("platform"):
        lookup.update(zip(((p, k) for k in build_keys(rows)), rows.seconds))
    sim = ~timings.live
    matched = pd.Series([lookup.get(k, np.nan) for k in zip(timings.platform, timings.attempted_build)],
                        index=timings.index)
    timings["build_seconds"] = matched.fillna(timings.platform.map(step_seconds))
    if sim.any():
        print(f"simulated attempts with a recorded build time: {matched[sim].notna().mean():.0%}")
    simulated_seconds = (timings.session_elapsed_seconds + (E.FIRST - 1) * timings.platform.map(step_seconds)
                         + timings.groupby("sid").build_seconds.cumsum())
    timings["tuning_hours"] = np.where(timings.live, timings.session_elapsed_seconds, simulated_seconds) / 3600
    hours = timings.pivot_table(index="sid", columns="step", values="tuning_hours",
                                aggfunc="first").reindex(index=sessions.sid, columns=STEPS)

    default_perf, median_perf = E.default_perf, E.median_perf
    gain_reference = default_perf.reindex(E.PLATFORMS).fillna(median_perf) if default_perf.size else median_perf
    gain_name = (getattr(E, "baseline_names", {}).get("default build (%)", "default build") if default_perf.size
                 else "median measured build")
    if default_perf.size and default_perf.reindex(E.PLATFORMS).isna().any():
        print("default build missing on some platforms → median measured build used there")
    gain = 100 * (E.found.div(sessions.platform.map(gain_reference).to_numpy(), axis=0) - 1)
    breakeven = hours / (gain / 100).where(gain > 0)   # hours of running the tuned build until the tuning time is saved
    random_gain = (E.random_curve.mul(E.reference.reindex(E.random_curve.index), axis=0)
                   .div(gain_reference.reindex(E.random_curve.index), axis=0) - 100)

    best, budget, rows = E.TOP[0], E.budget, []
    for p in E.PLATFORMS:
        mask = (pair_mask(E, best) & (sessions.platform == p)).to_numpy()
        h, g, b = hours[mask].mean(), gain[mask].mean(), breakeven[mask].mean()
        rg = random_gain.loc[p, budget] if p in random_gain.index else np.nan
        rows.append({"platform": p, "min per build": step_seconds.get(p, np.nan) / 60,
                     f"tuning h ({budget} builds)": h[budget], f"gain at {budget} (%)": g[budget],
                     f"random gain at {budget} (%)": rg, f"break-even h at {budget}": b[budget],
                     "best stop (builds)": b.idxmin() if b.notna().any() else np.nan, "break-even h there": b.min()})
    payoff = pd.DataFrame(rows).set_index("platform")
    display(Markdown(
        f"**Best pair:** `{label(best)}`. *at {budget}* = after {budget} builds; *gain* = how much faster the best build "
        f"found is than the {gain_name}; *break-even h* = hours of running the application with that build until the "
        f"time it saves equals the tuning time (tuning h / gain); *best stop* = number of builds with the shortest "
        f"break-even, *break-even h there* = that break-even."))
    display(payoff.style.format(precision=1, na_rep="–"))


# ---------------------------------------------------------------------------------------------------------
# Over applications: the main metric (average AUC)
def evaluate_apps(approach, apps=APPS, **kwargs):
    """evaluate() per application; applications without sessions are left out with a note."""
    evals = {}
    for app in apps:
        try:
            evals[app] = evaluate(approach, app, **kwargs)
        except FileNotFoundError as error:
            print(f"{APP_NAME[app]}: left out ({error})")
    return evals


def cross_app(evals, top_n=10, one_per_historical=False):
    """All pairs ranked by the average AUC over the applications. Only pairs with sessions on every application;
    the others are listed. rank <app> = position among these pairs on that application alone."""
    app_auc = pd.DataFrame({app: E.ranking.auc for app, E in evals.items()})
    app_delta = pd.DataFrame({app: E.ranking.delta for app, E in evals.items()})
    app_fit0 = pd.DataFrame({app: E.ranking["AUC fit 0"] for app, E in evals.items()})
    incomplete = app_auc.index[app_auc.isna().any(axis=1)]
    if len(incomplete):
        print(f"left out {len(incomplete)} pairs without sessions on every application "
              f"(e.g. {', '.join(label(p) for p in incomplete[:3])})")
    pairs = app_auc.index[app_auc.notna().all(axis=1)]
    auc, delta = app_auc.loc[pairs], app_delta.loc[pairs]
    ranks = auc.rank(ascending=False, method="min").astype(int)
    cross = pd.DataFrame({"auc": auc.mean(axis=1), "delta": delta.mean(axis=1),
                          "average rank": ranks.mean(axis=1),
                          "AUC fit 0": app_fit0.loc[pairs].mean(axis=1, skipna=False),
                          "worst app Δ": delta.min(axis=1),
                          "targets": pd.Series([sum(len(E.cell.loc[p]) for E in evals.values()) for p in pairs],
                                               index=pairs),
                          "targets > random": pd.Series([sum(int((E.cell.loc[p].delta > 0).sum())
                                                             for E in evals.values()) for p in pairs], index=pairs),
                          "model s / session": pd.DataFrame({a: E.ranking["model s / session"]
                                                             for a, E in evals.items()}).loc[pairs].mean(axis=1)})
    cross = cross.join(auc.rename(columns=lambda a: f"AUC {APP_NAME[a]}")).join(
        ranks.rename(columns=lambda a: f"rank {APP_NAME[a]}")).sort_values("auc", ascending=False)
    cross.index.names = PAIR
    cross.insert(0, "rank", np.arange(1, len(cross) + 1))
    candidates = cross.drop(index=[RANDOM_PAIR], errors="ignore")
    if one_per_historical:
        candidates = candidates.groupby(level="historical", sort=False).head(1)
    top = candidates.head(top_n).index.tolist()
    random_auc = np.mean([E.RANDOM_AUC for E in evals.values()])
    return SimpleNamespace(table=cross, TOP=top, candidates=candidates, random_auc=random_auc, evals=evals,
                           apps=list(evals), top_n=top_n, STYLE=line_styles(top))


def cross_table(C):
    table = C.table.rename(columns={"auc": "average AUC", "delta": "average Δ vs random"})
    return scrollable(table.style.format(precision=2).format("{:.0f}", subset=["targets", "targets > random"]).apply(
        lambda row: ["font-weight: bold" if row.name in C.TOP else ""] * len(row), axis=1))


def cross_auc_breakdowns(C, draws=2000, seed=0):
    """Compare cross-application AUC by model, platform omission, normalization, and cold start."""
    by_app = {}
    for app, E in C.evals.items():
        keys = [*PAIR, "platform"]
        fit0 = E.sessions[(E.sessions.seed == 0) & (E.sessions.historical != COLD)]
        cells = E.cell.loc[E.cell.index.droplevel("platform").isin(C.table.index), ["auc"]].copy()
        cells["fit0"] = fit0.groupby(keys).auc.mean()
        cells["seconds"] = E.sessions.groupby(keys).model_seconds.mean()
        cells["random"] = cells.index.get_level_values("platform").map(E.random_auc)
        by_app[app] = cells.reset_index().assign(application=app)
    cells = pd.concat(by_app.values(), ignore_index=True)

    deviation = _omittable_platform_deviations(cells)
    omitted = deviation.idxmax() if not deviation.empty else None
    retained_cells = cells[cells.platform != omitted]

    cold_cells = cells[cells.historical == COLD]
    cold_deviation = _omittable_platform_deviations(cold_cells)
    cold_omitted = cold_deviation.idxmax() if not cold_deviation.empty else None
    cold_retained_cells = cold_cells[cold_cells.platform != cold_omitted]

    # By pretraining model: the cold-start row averages the cold-start active sampling models, not the random policy
    learned = cells[cells.local != "random"]
    return SimpleNamespace(
        pretraining=_cross_auc_summary(learned, C.apps, ["historical"], draws, seed),
        sampling=_cross_auc_summary(cells, C.apps, ["local"], draws, seed),
        without_platform=_cross_auc_summary(retained_cells, C.apps, PAIR, draws, seed),
        normalized=_cross_auc_summary(cells, C.apps, PAIR, draws, seed, normalized=True),
        pretraining_without_platform=_cross_auc_summary(retained_cells[retained_cells.local != "random"], C.apps,
                                                        ["historical"], draws, seed),
        omitted_platform=omitted,
        pretraining_by_omitted_platform={
            platform: _cross_auc_summary(learned[learned.platform != platform], C.apps, ["historical"], draws, seed)
            for platform in sorted(deviation.index)},
        cold_start=_cross_auc_summary(cold_cells, C.apps, PAIR, draws, seed).drop(
            columns="AUC fit 0", errors="ignore"),
        cold_start_without_platform=_cross_auc_summary(cold_retained_cells, C.apps, PAIR, draws, seed).drop(
            columns="AUC fit 0", errors="ignore"),
        cold_start_omitted_platform=cold_omitted,
    )


def _omittable_platform_deviations(cells):
    """Score each platform by its median absolute deviation from pair/app medians."""
    median = cells.groupby(["application", *PAIR]).auc.transform("median")
    deviation = (cells.auc - median).abs().groupby(cells.platform).median()
    platforms = cells.groupby("application").platform.unique()
    protected = [values[0] for values in platforms if len(values) == 1]
    return deviation.drop(index=protected, errors="ignore")


def omitted_platform_matrix(tables):
    """Average AUC (and rank) per row with each platform omitted in turn, plus the mean over the omissions."""
    tables = {p: t for p, t in tables.items() if not t.empty}
    if not tables:
        return pd.DataFrame()
    auc = pd.DataFrame({f"without {p}": t["average AUC"] for p, t in tables.items()})
    ranks = pd.DataFrame({f"rank without {p}": t["rank"] for p, t in tables.items()})
    table = pd.DataFrame({"mean AUC over omissions": auc.mean(axis=1), "min": auc.min(axis=1),
                          "max": auc.max(axis=1), "mean rank": ranks.mean(axis=1),
                          "worst rank": ranks.max(axis=1)})
    table = table.join(auc).join(ranks).sort_values("mean AUC over omissions", ascending=False, kind="stable")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def _cross_auc_summary(cells, apps, groups, draws, seed, *, normalized=False):
    """Average counterpart models within target, targets within app, and then apps with equal weight."""
    targets = cells.groupby([*groups, "application", "platform"])[["auc", "fit0", "seconds", "random"]].mean()
    if normalized:
        # Random already reaches the ceiling on these targets, so there is no improvement to normalize by.
        targets = targets[targets.random < 100 - 1e-9]
    targets["delta"] = targets.auc - targets.random
    targets["score"] = targets.delta / (100 - targets.random) if normalized else targets.auc
    targets["above random"] = targets.delta.gt(0)
    if targets.empty:
        return pd.DataFrame()

    by_app = targets.groupby([*groups, "application"]).mean()
    scores = by_app.score.unstack("application").reindex(columns=apps).dropna()
    if scores.empty:
        return pd.DataFrame()
    rows = scores.index
    ranks = scores.rank(ascending=False, method="min").astype(int)
    raw_auc = by_app.auc.unstack("application").loc[rows]
    deltas = by_app.delta.unstack("application").loc[rows]
    fit0 = by_app.fit0.unstack("application").loc[rows]
    seconds = by_app.seconds.unstack("application").loc[rows]
    grouped = targets.groupby(level=groups)

    rng = np.random.default_rng(seed)
    bootstrap = np.zeros((draws, len(rows)))
    for app in apps:
        grid = targets.xs(app, level="application").score.unstack("platform").reindex(rows).to_numpy()
        bootstrap += _bootstrap_platform_means(grid, draws, rng)
    low, high = np.nanpercentile(bootstrap / len(apps), [2.5, 97.5], axis=0)

    metric = "average normalized AUC" if normalized else "average AUC"
    table = pd.DataFrame({
        metric: scores.mean(axis=1), "95% CI low": low, "95% CI high": high,
        "target min": grouped.score.min().loc[rows], "target max": grouped.score.max().loc[rows],
        "average Δ vs random": deltas.mean(axis=1), "average rank": ranks.mean(axis=1),
        "AUC fit 0": fit0.mean(axis=1, skipna=False), "worst app Δ": deltas.min(axis=1),
        "targets": grouped.size().loc[rows], "targets > random": grouped["above random"].sum().loc[rows],
        "model s / session": seconds.mean(axis=1),
    }, index=rows)
    if normalized:
        table.insert(5, "average AUC", raw_auc.mean(axis=1))
        table = table.join(scores.rename(columns=lambda app: f"normalized AUC {APP_NAME[app]}"))
    table = table.join(raw_auc.rename(columns=lambda app: f"AUC {APP_NAME[app]}"))
    table = table.join(ranks.rename(columns=lambda app: f"rank {APP_NAME[app]}"))
    table = table.sort_values(metric, ascending=False, kind="stable")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def cross_auc_summary_table(table, top_n=10, one_per_historical=False):
    if table.empty:
        return Markdown("No rows have usable scores on every application.")
    candidates = table
    if isinstance(table.index, pd.MultiIndex):
        candidates = table.drop(index=[RANDOM_PAIR], errors="ignore")
        if one_per_historical:
            candidates = candidates.groupby(level="historical", sort=False).head(1)
    top = set(candidates.head(top_n).index)
    integers = [col for col in table if col in ("rank", "worst rank", "targets", "targets > random")
                or col.startswith("rank ")]
    style = table.style.format(precision=2, na_rep="–").format("{:.0f}", subset=integers)
    if "average normalized AUC" in table:
        normalized = ["average normalized AUC", "95% CI low", "95% CI high", "target min", "target max",
                      *(col for col in table if col.startswith("normalized AUC "))]
        style = style.format("{:.3f}", subset=normalized)
    return scrollable(style.apply(lambda row: ["font-weight: bold" if row.name in top else ""] * len(row), axis=1))


def _bootstrap_platform_means(grid, draws, rng):
    platforms = grid.shape[-1]
    samples = rng.integers(0, platforms, size=(draws, platforms))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmean(grid[..., sample], axis=-1) for sample in samples])


def cross_bootstrap(C, draws=2000, seed=0):
    """Resample the targets within every application (2000×) and average the per-application AUC: the
    uncertainty that comes from which platforms happen to be targets."""
    rng = np.random.default_rng(seed)
    pairs = C.table.index
    total = 0
    for E in C.evals.values():
        grids = [E.cell[col].unstack("platform").reindex(index=pairs, columns=E.PLATFORMS).to_numpy()
                 for col in ("auc", "delta")]
        total = total + _bootstrap_platform_means(np.stack(grids), draws, rng)
    auc, delta = (total / len(C.evals)).transpose(1, 0, 2)
    return auc, delta


def figure_cross_ranking(C, shown=None):
    """Average AUC of every pair (dot, with 95 % bootstrap over targets) and its AUC per application."""
    table = C.table if shown is None else C.table.head(shown)
    boot_auc, _ = cross_bootstrap(C)
    low = pd.Series(np.nanpercentile(boot_auc, 2.5, axis=0), C.table.index)
    high = pd.Series(np.nanpercentile(boot_auc, 97.5, axis=0), C.table.index)
    rows = table.index.tolist()
    y = {pair: len(rows) - 1 - i for i, pair in enumerate(rows)}
    fig, ax = plt.subplots(figsize=(11.5, 0.2 * len(rows) + 2.4), layout="constrained")
    for app in C.apps:
        column = table[f"AUC {APP_NAME[app]}"]
        ax.scatter(column, [y[p] for p in rows], s=14, marker="|", color=APP_COLOUR[app], alpha=0.9, zorder=2,
                   linewidth=1.6, label=APP_NAME[app])
    for pair in rows:
        colour = ACCENT if pair in C.TOP else INK if pair == RANDOM_PAIR else OTHER
        ax.hlines(y[pair], low[pair], high[pair], color=colour, lw=1.1, zorder=3)
        ax.scatter(table.loc[pair, "auc"], y[pair], s=36, marker="D" if pair == RANDOM_PAIR else "o", zorder=4,
                   color=colour if pair[0] != COLD or pair == RANDOM_PAIR else SURFACE,
                   edgecolor=colour if pair[0] == COLD else SURFACE, linewidth=1.3)
    ax.axvline(C.random_auc, color=INK2, ls="--", lw=1.6, label=f"random, expected ({C.random_auc:.1f})")
    ax.set_yticks([y[p] for p in rows], [f"{int(table.loc[p, 'rank'])}. {label(p)}" for p in rows], fontsize=8)
    for tick, pair in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if pair in C.TOP or pair == RANDOM_PAIR else MUTED)
        tick.set_fontweight("bold" if pair in C.TOP else "normal")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.spines["left"].set_visible(False)
    style_axis(ax)
    ax.xaxis.set_tick_params(labeltop=True)
    ax.set_xlabel("AUC (% of reference)")
    handles, labels_ = ax.get_legend_handles_labels()
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=ACCENT, label=f"average AUC, top {len(C.TOP)}"),
               Line2D([], [], ls="", marker="o", ms=6, color=OTHER, label="average AUC, other pairs"),
               Line2D([], [], ls="", marker="o", ms=6, mfc=SURFACE, mec=OTHER, label="cold start"),
               Line2D([], [], color=OTHER, lw=1.1, label="95 % bootstrap over targets")] + handles
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9.5)
    ax.set_title(f"Average AUC over {', '.join(APP_NAME[a] for a in C.apps)}"
                 + (f" (best {len(rows)} pairs)" if shown else ""), **TITLE_STYLE)
    plt.show()


def figure_cross_curves(C, pairs=None):
    """Best build found so far per application (one panel each) for the top pairs of the average ranking."""
    pairs = pairs or C.TOP
    styles = line_styles(pairs)
    cols = 2
    rows_ = int(np.ceil(len(C.apps) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(14, 4.6 * rows_ + 1), layout="constrained", squeeze=False)
    for ax, app in zip(axes.flat, C.apps):
        E = C.evals[app]
        _draw_curves(E, ax, None, pairs, styles)
        ax.set_title(f"{APP_NAME[app]} ({E.ON_PLATFORMS})", loc="left", fontsize=12, weight="bold")
    label_bottom(axes, len(C.apps), "builds measured")
    fig.supylabel("best build so far (% of reference)", fontsize=11)
    handles, labels_ = {}, {}
    for ax in axes.flat[:len(C.apps)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"Best build found so far: top {len(pairs)} pairs of the average ranking", fontsize=14, weight="bold")
    plt.show()


def figure_cross_targets(C, pairs=None):
    """Δ AUC vs random on every target (application / platform) for the top pairs: is a lead carried by a few
    targets? Column label: platform and what the pretrained models were trained on there."""
    rows = (pairs or C.TOP) + ([RANDOM_PAIR] if RANDOM_PAIR in C.table.index else [])
    columns, labels_, separators = [], [], []
    for app in C.apps:
        E = C.evals[app]
        if columns:
            separators.append(len(columns))
        for p in E.PLATFORMS:
            columns.append(E.cell.delta.xs(p, level="platform").reindex(rows).rename((app, p)))
            trained = E.trained_on.get(p)
            labels_.append(f"{APP_NAME[app]} · {p}" + (f"\n← {trained.replace('+', ' + ')}" if isinstance(trained, str)
                                                       and E.approach != "fixed-application" else ""))
    grid = pd.concat(columns, axis=1)
    title = "Δ AUC vs. random per target (application · platform" + (
        "; ← trained on)" if any(E.approach != "fixed-application" for E in C.evals.values()) else ")")
    _delta_heatmap(grid, [f"{i}. {label(p)}" if p in C.TOP else label(p) for i, p in enumerate(rows, 1)],
                   labels_, title, separators, 90)


def figure_cross_certainty(C, shown=15):
    boot_auc, boot_delta = cross_bootstrap(C)
    table = C.table
    is_candidate = np.array([p in C.candidates.index for p in table.index])
    ranks = np.where(is_candidate, np.nan_to_num(boot_auc, nan=-np.inf), -np.inf).argsort(axis=1)[:, ::-1].argsort(axis=1)
    certainty = pd.DataFrame({"Δ vs random": table.delta, "ci low": np.nanpercentile(boot_delta, 2.5, axis=0),
                              "ci high": np.nanpercentile(boot_delta, 97.5, axis=0),
                              f"P(top {C.top_n})": (ranks < C.top_n).mean(axis=0),
                              "targets > random": table["targets > random"]}, index=table.index)
    n_targets = sum(len(E.PLATFORMS) for E in C.evals.values())
    _certainty_plot(certainty, table, C.TOP, C.top_n, n_targets, "average over applications", shown,
                    "targets > random")


def figure_fits(C, shown=15):
    """Fit 0 (the live fit, all runs) vs the refits on 80 % of the history (fits 1, 2, ...): per top pair the
    average AUC of every fit; the spread is what the history's sample changes."""
    rows = C.table.drop(index=COLD, level="historical", errors="ignore").head(shown).index.tolist()
    if not rows:
        print("no pairs with a historical model")
        return
    per_fit = {}
    for app, E in C.evals.items():
        s = E.sessions[E.sessions.historical != COLD]
        per_fit[app] = s.groupby([*PAIR, "seed", "platform"]).auc.mean().groupby([*PAIR, "seed"]).mean()
    per_fit = pd.DataFrame(per_fit).mean(axis=1, skipna=False).unstack("seed").reindex(rows)
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.8), layout="constrained")
    for i, pair in enumerate(rows[::-1]):
        values = per_fit.loc[pair]
        ax.hlines(i, values.min(), values.max(), color=NEUTRAL, lw=3)
        for fit, v in values.items():
            ax.scatter(v, i, s=50 if fit == 0 else 30, marker="D" if fit == 0 else "o", zorder=3,
                       color=ACCENT if fit == 0 else SERIES[0], edgecolor=SURFACE, linewidth=1)
    ax.axvline(C.random_auc, color=INK2, ls="--", lw=1.4)
    ax.set_yticks(range(len(rows)), [f"{int(C.table.loc[p, 'rank'])}. {label(p)}" for p in rows[::-1]], fontsize=9)
    ax.spines["left"].set_visible(False)
    style_axis(ax)
    ax.set_xlabel("average AUC over applications (% of reference)")
    handles = [Line2D([], [], ls="", marker="D", color=ACCENT, label="fit 0 (live: all runs)"),
               Line2D([], [], ls="", marker="o", color=SERIES[0], label="fits 1, 2, … (80 % of the history)"),
               Line2D([], [], color=INK2, ls="--", label="random (expected)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    ax.set_title("How much does the fit of the pretrained model matter?", **TITLE_STYLE)
    plt.show()


def held_out_selection(C):
    """The AUC of *choosing* a pair, without choosing it on the same targets: for every target, pick the pair with
    the best average AUC over all other targets and score it on the left-out target (leave one target out).
    The gap to the best pair's in-sample average AUC is how optimistic picking the best of many pairs is."""
    pairs = C.candidates.index
    per_app = {app: E.cell.auc.unstack("platform").reindex(index=pairs, columns=E.PLATFORMS)
               for app, E in C.evals.items()}
    rows = []
    for app, grid in per_app.items():
        for p in grid.columns:
            others = [per_app[a] if a != app else grid.drop(columns=p) for a in per_app]
            score = pd.concat([g.mean(axis=1) for g in others], axis=1).mean(axis=1)
            if score.isna().all():   # the only target: nothing left to choose a pair on
                continue
            chosen = score.idxmax()
            rows.append({"application": APP_NAME[app], "platform": p, "chosen pair": label(chosen),
                         "AUC": grid.loc[chosen, p],
                         "random AUC": C.evals[app].random_auc.get(p, np.nan)})
    held = pd.DataFrame(rows, columns=["application", "platform", "chosen pair", "AUC", "random AUC"])
    held["Δ vs random"] = held.AUC - held["random AUC"]
    return held


def compare_approaches(by_approach, platforms_of=None):
    """AUC per application, on the targets of `platforms_of` (an approach in by_approach; default: the last),
    for random, the best cold start and the best pair of every approach (best by that approach's average AUC),
    plus the held-out selection (pair chosen without the target, held_out_selection)."""
    names = list(by_approach)
    base = by_approach[platforms_of or names[-1]]
    rows = []
    cold_source = next((C for C in by_approach.values() if COLD in C.table.index.get_level_values(0)), None)
    best_cold = (cold_source.table.drop(index=[RANDOM_PAIR], errors="ignore").loc[[COLD]].index[0]
                 if cold_source is not None and (cold_source.table.index.get_level_values(0) == COLD).sum() > 1 else None)
    held = {name: held_out_selection(C).set_index(["application", "platform"]).AUC for name, C in by_approach.items()}
    for app, E in base.evals.items():
        platforms = E.PLATFORMS
        row = {"application": APP_NAME[app], "targets": len(platforms),
               "random": E.random_auc.reindex(platforms).mean()}
        if best_cold is not None and app in cold_source.evals:
            row[f"cold start: {best_cold[1]}"] = (cold_source.evals[app].cell.auc.xs(best_cold)
                                                  .reindex(platforms).mean())
        for name, C in by_approach.items():
            if app not in C.evals or not C.TOP:
                continue
            best = C.TOP[0]
            cell = C.evals[app].cell.auc
            row[f"{name}: {label(best)}"] = cell.xs(best).reindex(platforms).mean() if best in cell.index.droplevel(
                "platform") else np.nan
            row[f"{name}: held-out choice"] = held[name].reindex(
                [(APP_NAME[app], p) for p in platforms]).mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("application")
    table.loc["average"] = table.mean()
    table.loc["average", "targets"] = table.targets.drop("average").sum()
    return table.astype({"targets": int})


def figure_compare(table, title):
    values = table.drop(columns="targets")
    fig, ax = plt.subplots(figsize=(12, 0.25 * values.size + 2.6), layout="constrained")
    n = len(values.columns)
    # random grey, cold start neutral; per approach one colour: best pair solid, held-out choice hatched
    approaches = list(dict.fromkeys(c.split(":")[0] for c in values.columns if c.split(":")[0] in APPROACHES))
    for j, column in enumerate(values.columns):
        name = column.split(":")[0]
        colour = (INK2 if column == "random" else NEUTRAL if name == "cold start"
                  else SERIES[approaches.index(name) % len(SERIES)])
        held = "held-out" in column
        offsets = np.arange(len(values)) + (j - (n - 1) / 2) * 0.8 / n
        ax.barh(offsets, values[column], height=0.8 / n, color=SURFACE if held else colour, edgecolor=colour,
                hatch="////" if held else None, lw=1.2, label=column)
    ax.set_yticks(range(len(values)), values.index)
    ax.invert_yaxis()
    low = np.nanmin(values.to_numpy(float))
    ax.set_xlim(max(0, np.floor(low - 1)), 100.3)
    style_axis(ax)
    ax.set_xlabel("AUC (% of reference), mean over the targets")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=9.5)
    ax.set_title(title, **TITLE_STYLE)
    plt.show()


def held_out_by_target(by_approach, platforms_of):
    """Δ vs random of the held-out choice (held_out_selection) per target of `platforms_of`, one column per approach
    (NaN where an approach has no sessions on that target)."""
    columns = {name: held_out_selection(C).set_index(["application", "platform"])["Δ vs random"]
               for name, C in by_approach.items()}
    return pd.DataFrame(columns).reindex(columns[platforms_of].index)


def figure_held_out_by_target(table, this):
    """One panel per other approach: Δ of the held-out choice per target, the other approach (x) vs `this` (y).
    Above the diagonal: `this` does better on that target."""
    others = [c for c in table.columns if c != this]
    if not others:
        return
    fig, axes = plt.subplots(1, len(others), figsize=(5.8 * len(others), 5.6), layout="constrained", squeeze=False)
    names = {v: k for k, v in APP_NAME.items()}
    for ax, other in zip(axes[0], others):
        both = table[[other, this]].dropna()
        values = both.to_numpy(float)
        low = np.floor(min(values.min(initial=0), 0)) - 0.5
        high = np.ceil(max(values.max(initial=0), 0)) + 0.5
        ax.plot([low, high], [low, high], color=NEUTRAL, lw=1.2, zorder=1)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        for app, rows in both.groupby(level="application", sort=False):
            ax.scatter(rows[other], rows[this], s=46, color=APP_COLOUR[names[app]], edgecolor=SURFACE, lw=0.8,
                       label=app, zorder=3)
        above = int((both[this] > both[other]).sum())
        ax.text(0.03, 0.97, f"{this} better on {above} of {len(both)} targets", transform=ax.transAxes,
                va="top", fontsize=10, color=INK2)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{other}: Δ AUC vs random (pp)")
        ax.set_ylabel(f"{this}: Δ AUC vs random (pp)")
        style_axis(ax, "both")
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="outside lower center", ncol=len(labels_), frameon=False)
    fig.suptitle("Held-out choice per target: which approach does better where?", x=0.01, ha="left", fontsize=15,
                 weight="bold")
    plt.show()


def training_table(C, held=None):
    """Per target: what the pretrained models were trained on there and the Δ vs random of the top pair, the
    held-out choice and the best cold start (approach 2: does a second training application help?)."""
    held = held_out_selection(C) if held is None else held
    held = held.set_index(["application", "platform"])["Δ vs random"]
    cold = [p for p in C.table.index if p[0] == COLD and p != RANDOM_PAIR]
    shown = {"top pair": C.TOP[0] if C.TOP else None, "cold start": cold[0] if cold else None}
    rows = []
    for app, E in C.evals.items():
        for p in E.PLATFORMS:
            trained = E.trained_on.get(p)
            delta = E.cell.delta.xs(p, level="platform")
            row = {"application": APP_NAME[app], "platform": p, "trained on": trained,
                   "training applications": len(trained.split("+")) if isinstance(trained, str) else np.nan,
                   "held-out choice": held.get((APP_NAME[app], p), np.nan)}
            for name, pair in shown.items():
                if pair is not None:
                    row[f"{name}: {label(pair)}"] = delta.get(pair, np.nan)
            rows.append(row)
    return pd.DataFrame(rows).set_index(["application", "platform"])


def figure_training(table):
    """Δ vs random of the held-out choice per target, grouped by the number of training applications on that
    platform (dots: targets, coloured by application; bar: mean)."""
    names = {v: k for k, v in APP_NAME.items()}
    groups = sorted(table["training applications"].dropna().unique())
    if not groups:
        return
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for x, n in enumerate(groups):
        rows = table[table["training applications"] == n]
        ax.hlines(rows["held-out choice"].mean(), x - 0.3, x + 0.3, color=INK, lw=2.5, zorder=4)
        for app, part in rows.groupby(level="application", sort=False):
            ax.scatter(x + rng.uniform(-0.2, 0.2, len(part)), part["held-out choice"], s=46,
                       color=APP_COLOUR[names[app]], edgecolor=SURFACE, lw=0.8, zorder=3,
                       label=app if x == 0 or app not in ax.get_legend_handles_labels()[1] else None)
    ax.axhline(0, color=NEUTRAL, lw=1.2)
    ax.set_xticks(range(len(groups)), [f"{int(n)} training application{'s' if n > 1 else ''}\n"
                                       f"({(table['training applications'] == n).sum()} target{'s' if (table['training applications'] == n).sum() != 1 else ''})"
                                       for n in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("held-out choice: Δ AUC vs random (pp)")
    style_axis(ax, "y")
    handles, labels_ = ax.get_legend_handles_labels()
    keep = dict(zip(labels_, handles))
    keep["mean"] = Line2D([], [], color=INK, lw=2.5)
    fig.legend(keep.values(), keep.keys(), loc="outside lower center", ncol=len(keep), frameon=False)
    ax.set_title("Does a second training application on the platform help?", **TITLE_STYLE)
    plt.show()
