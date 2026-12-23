"""Transfer learning across applications: what the pretrained model is fitted on.

`--transfer` chooses the history of the pretrained model (`--pretrained`):
    platform     (default) the same application on the other machines, the transfer so far
    application  the other applications measured on this machine: the target application has no
                 history, e.g. trained on llama.cpp, GROMACS and MILC of one GPU, sampled on WarpX
    nothing-fixed  other applications on other platforms (ml/nothing_fixed.py)

Application transfer (CrossApplicationModel)
- Build options of different applications are different CMake switches (GGML_*, GMX_*, WarpX_*, ...).
  The pretrained model sees what means the same everywhere:
  - the compiler flags: the catalog group "compiler" of every flags.json (-O, -march, -fvectorize, ...)
    and the clang GPU flags "cuda:<group>";
  - shared concepts of the application's own options, read from option names and values by generic
    rules (ml/concepts.py): GMX_DOUBLE, PRECISION and WarpX_PRECISION are all "concept:precision",
    GGML_LTO, -flto and WarpX_IPO "concept:lto", ... An application that is not known yet gets them
    from the same rules.
  - optionally (--abstract-flags) the LLM classification of the application's own options into the
    abstract flags of properties/abstract_flags/abstract_flags_schema.json (<folder>/<application>.json,
    one prompt per application): e.g. GGML_CUDA_FA -> "concept:fused_kernels". The options it decides
    (mapped or unmapped) override the rules. Off by default: the generic rules alone transferred better
    in the replay ablation (ml/README.md).
  - Only the concepts the target application can vary (target_concepts): a concept only the training
    applications have would be "not passed" in every target build and mislead the model.
- What the application is like comes from its properties (properties/<source>/<application>.json, e.g.
  memory access pattern, synchronization), added as context columns next to the hardware features
  (hw.app:<property>). Models with hardware inputs learn flag effects per application property; the
  no-hardware-* models ignore the context and learn the average flag effect over the applications.
- Performance is relative to the best build of each application on each machine, so the applications
  have the same scale.
- The application's own options without a shared concept (and compiler flag values no other
  application had) get no effect from the pretrained model: only the local model learns them
  (`unseen_values` counts them).
"""

import json
import os
import warnings
from pathlib import Path

import pandas as pd

from .concepts import CONCEPT, abstract_options, concepts, read_abstract_flags, read_schema
from .load import APPS, CFG, DEFAULT, HW, REPOSITORY_ROOT, app_options, columns, load_table, DEFAULT_RESULTS, strip
from .models.common import configs
from .validation import CLANG_CUDA_FLAGS, flag_catalog


NOTHING_FIXED = "nothing-fixed"
CROSS_APPLICATION_TRANSFERS = ("application", NOTHING_FIXED)
TRANSFERS = ("platform", *CROSS_APPLICATION_TRANSFERS)
DEFAULT_TRANSFER = "platform"

# Application properties: one JSON per application, extracted from its source code (properties/README.md)
DEFAULT_PROPERTIES = REPOSITORY_ROOT / "properties" / "GPT_6.2_Medium"
PROPERTY_FILES = {"llama.cpp": "llama"}
# Context column of an application property: hw.app:<property>
APPLICATION_FEATURE = "app:"
# LLM classification of the application's options into abstract flags: <folder>/<application>.json.
# Opt-in (--abstract-flags FOLDER, i.e. the environment variable ABSTRACT_FLAGS): the replay ablation of
# 2026-12-04 (ml/README.md) found the generic rules of ml/concepts.py alone better on the 4 applications.
ABSTRACT_FLAGS = REPOSITORY_ROOT / "properties" / "abstract_flags"
ABSTRACT_FLAGS_VARIABLE = "ABSTRACT_FLAGS"
ABSTRACT_FLAG_SCHEMA = ABSTRACT_FLAGS / "abstract_flags_schema.json"


def application_features(application, properties=None):
    """{"app:<property>": value} of an application, from properties/<source>/<application>.json."""
    path = Path(properties or DEFAULT_PROPERTIES) / f"{PROPERTY_FILES.get(application, application)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"application properties of {application} missing: {path} "
                                f"(see properties/README.md, or pass --app-properties)")
    return {APPLICATION_FEATURE + name: value for name, value in json.loads(path.read_text()).items()}


def abstract_flags(application, folder=None):
    """The application's abstract flag file (read_abstract_flags) in folder (default: the environment
    variable ABSTRACT_FLAGS); None without a folder or a file: the rules of ml/concepts.py only."""
    folder = folder or os.environ.get(ABSTRACT_FLAGS_VARIABLE)
    if not folder:
        return None
    path = Path(folder) / f"{PROPERTY_FILES.get(application, application)}.json"
    if not path.is_file():
        warnings.warn(f"no abstract flags of {application} ({path}): its options get the rules of ml/concepts.py only")
        return None
    schema = next((s for s in (Path(folder).parent / ABSTRACT_FLAG_SCHEMA.name, ABSTRACT_FLAG_SCHEMA) if s.is_file()), None)
    return read_abstract_flags(path, read_schema(schema) if schema else None)


def catalog_values(catalog):
    """{option: [values]} of a flags.json (nested groups, e.g. per device)."""
    found = {}
    for name, value in catalog.items():
        if isinstance(value, list) and name != "invalid_combinations":
            found.setdefault(name, []).extend(str(v) for v in value)
        elif isinstance(value, dict):
            for option, values in catalog_values(value).items():
                found.setdefault(option, []).extend(values)
    return found


def target_concepts(application, abstract):
    """The shared concepts the target application can vary: the abstract flags of its file with two or
    more values, and the rule concepts of its other options (flags.json and the clang GPU flags).

    Only these columns are used. A concept only other applications have would be constant ("not
    passed") for every build of the target, and the pretrained model would read the target's builds as
    those builds of the training applications that lack it: e.g. llama.cpp's GPU-only flags are "not
    passed" in its CPU builds, so GROMACS' CUDA builds would be predicted like llama.cpp CPU builds.
    None: the catalog is unknown, no restriction."""
    try:
        options = catalog_values(flag_catalog(application))
    except (KeyError, FileNotFoundError):
        return None
    options.update({name: sorted(values) for name, values in CLANG_CUDA_FLAGS.items()})
    found = {CONCEPT + name for name, entry in (abstract or {}).get("flags", {}).items() if len(entry["values"]) > 1}
    covered = abstract_options(abstract) if abstract else set()
    for option, values in options.items():
        if option not in covered:
            for value in values:
                found |= set(concepts({option: value}))
    return found


def transferable_options(application):
    """Options that mean the same in every application: compiler flags and clang GPU flags."""
    catalog = flag_catalog(application)
    return (set(catalog.get("compiler", {})) | set(catalog.get("cuda_compiler", {}))
            | set(CLANG_CUDA_FLAGS))


def training_data(paths, application, *, applications=None, prompt=512, generate=128, exclude=None,
                  exclude_percent=0.0, exclude_seed=0):
    """Runs of the other applications, the history of application transfer.

    paths: folders/ZIPs (default: the results folders of the other applications).
    applications: only these applications (default: all except the target).
    exclude: regex exclude
    exclude_percent: percentage [0, 100) to exclude
    exclude_seed: RNG for exclude_percent
    """
    others = [app for app in (applications or APPS) if app != application]
    if not others:
        raise ValueError(f"application transfer to {application} needs another application")
    paths = paths or [DEFAULT_RESULTS[app] for app in others if DEFAULT_RESULTS[app].exists()]
    if not paths:
        raise ValueError(f"application transfer to {application}: no results of {', '.join(others)} found; "
                         f"pass their result folders with --pretrain-data")
    table = load_table(
        paths,
        None,
        skip_invalid_json=True,
        prompt=prompt,
        generate=generate,
        exclude=exclude,
        exclude_percent=exclude_percent,
        exclude_seed=exclude_seed,
    )
    return table[table.application.isin(others)]


def application_history(table, application, platform, *, pretrain_on=None):
    """Runs of the other applications on this machine.

    pretrain_on: words; machines whose name contains one of them instead of the exact platform name
    (e.g. when the live machine reports its name differently from the history).
    """
    rows = table[table.application != application]
    if pretrain_on:
        return rows[rows.platform.map(lambda name: any(part in name for part in pretrain_on))]
    return rows[rows.platform == platform]


def platform_history(table, platform, *, pretrain_on=None):
    """Runs from platforms other than the target platform. The CPU-only and the CUDA runs of one machine
    are two platforms ("<CPU>" and "<CPU> + CUDA device", ml.load.platform_name), so a target keeps the
    other one in its history."""
    rows = table[table.platform != platform]
    if pretrain_on:
        return rows[rows.platform.map(lambda name: any(part in name for part in pretrain_on))]
    return rows


def cross_application_history(transfer, table, application, platform, *, pretrain_on=None):
    if transfer == NOTHING_FIXED:
        from .nothing_fixed import nothing_fixed_history
        return nothing_fixed_history(table, application, platform, pretrain_on=pretrain_on)
    return application_history(table, application, platform, pretrain_on=pretrain_on)


class CrossApplicationModel:
    """A performance model fitted on other applications, predicting the target application.

    model_type: any model constructor of MODEL_TYPES (e.g. seeded with random_state).
    Same interface as a pretrained model: predict_performance and values.
    """

    def __init__(self, model_type, application, properties=None, *, app_features=None):
        self.model_type = model_type
        self.application = application
        self.properties = properties
        self.features = (application_features(application, properties) if app_features is None
                         else {APPLICATION_FEATURE + name: value for name, value in app_features.items()})
        self.abstract = abstract_flags(application)
        self.concepts = target_concepts(application, self.abstract)

    def training_table(self, table):
        """One table of all applications: compiler flags, hardware and application context."""
        frames = []
        for app, runs in table.groupby("application"):
            runs = app_options(runs)
            shared = [CFG + option for option in sorted(transferable_options(app)) if CFG + option in runs]
            frame = runs[["platform", "performance", *columns(runs, HW), *shared]].copy()
            # The application's own options, as shared concepts (abstract flags: precision, lto, ...)
            abstract = abstract_flags(app)
            hardware = [{strip(name): value for name, value in row.items()} for _, row in runs[columns(runs, HW)].iterrows()]
            meaning = pd.DataFrame([concepts(build, abstract, machine) for build, machine in zip(configs(runs), hardware)],
                                   index=runs.index)
            for name in meaning:
                if self.concepts is None or name in self.concepts:
                    frame[CFG + name] = meaning[name]
            # Relative to the best remaining build of this application on each machine
            frame["relative"] = frame.performance / frame.groupby("platform").performance.transform("max")
            for name, value in application_features(app, self.properties).items():
                frame[HW + name] = value
            frames.append(frame)
        if not frames:
            raise ValueError(f"application transfer to {self.application}: no runs of other applications")
        combined = pd.concat(frames, ignore_index=True)
        # A flag an application never passed is "not passed" there
        options = columns(combined, CFG)
        combined[options] = combined[options].fillna(DEFAULT).astype(str)
        return combined

    def fit(self, table):
        """table: runs of the other applications (application_history)."""
        self.trained_on = sorted(table.application.unique())
        self.platforms = sorted(table.platform.unique())
        self.model = self.model_type().fit(self.training_table(table))
        # Option values the pretrained model knows: unseen_count compares them with the target's
        self.values = self.model.values
        return self

    def predict_performance(self, hardware, builds):
        # The target application's context, and the shared concepts of its own options
        builds = [{**build, **{name: value for name, value in concepts(build, self.abstract, hardware).items()
                               if self.concepts is None or name in self.concepts}} for build in builds]
        return self.model.predict_performance({**hardware, **self.features}, builds)


def cross_application_model(transfer, model_type, application, platform, properties=None):
    if transfer == NOTHING_FIXED:
        from .nothing_fixed import NothingFixedModel
        return NothingFixedModel(model_type, application, platform, properties)
    return CrossApplicationModel(model_type, application, properties)


# The one place that decides what a pretrained model sees: live (ml.main) and the replay
# (active-sampling/simulate_approaches.py) both call these two functions.

def pretraining_history(transfer, table, history, application, platform, *, pretrain_on=None):
    """The runs the pretrained model of a target (application on platform) is fitted on.

    platform       table: the same application on the other platforms
    application    history: the other applications on this platform
    nothing-fixed  history: the other applications on the other platforms
    table: runs of the target application (may hold other applications); history: runs of the other
    applications (training_data). pretrain_on: words; only platforms whose name contains one of them.
    """
    if transfer == "platform":
        return platform_history(table[table.application == application], platform, pretrain_on=pretrain_on)
    if transfer not in CROSS_APPLICATION_TRANSFERS:
        raise ValueError(f"unknown transfer {transfer!r}")
    return cross_application_history(transfer, history, application, platform, pretrain_on=pretrain_on)


def fit_pretrained(transfer, model_type, runs, application, platform, properties=None):
    """Fit model_type (a MODEL_TYPES constructor, possibly seeded) on runs from pretraining_history."""
    if transfer == "platform":
        return model_type().fit(app_options(runs))
    return cross_application_model(transfer, model_type, application, platform, properties).fit(runs)


def describe_history(model):
    """One line for the log: what the pretrained model was fitted on."""
    if isinstance(model, CrossApplicationModel):
        return f"applications {', '.join(model.trained_on)} on {', '.join(model.platforms)}"
    return None
