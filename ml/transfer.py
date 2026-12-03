"""Transfer learning across applications: what the pretrained model is fitted on.

`--transfer` chooses the history of the pretrained model (`--pretrained`):
    platform     (default) the same application on the other machines, the transfer so far
    application  the other applications measured on this machine: the target application has no
                 history, e.g. trained on llama.cpp, GROMACS and MILC of one GPU, sampled on WarpX

Application transfer (CrossApplicationModel)
- Build options of different applications are different CMake switches (GGML_*, GMX_*, WarpX_*, ...).
  Only the compiler flags mean the same everywhere: the catalog group "compiler" of every flags.json
  (-O, -march, -fvectorize, ...) and the clang GPU flags "cuda:<group>". The pretrained model sees only
  these, so its predictions for the new application depend on the compiler flags alone.
- What the application is like comes from its properties (properties/<source>/<application>.json, e.g.
  memory access pattern, synchronization), added as context columns next to the hardware features
  (hw.app:<property>). Models with hardware inputs learn flag effects per application property; the
  no-hardware-* models ignore the context and learn the average flag effect over the applications.
- Performance is relative to the best build of each application on each machine, so the applications
  have the same scale.
- The application's own options (and compiler flag values no other application had) get no effect from
  the pretrained model: only the local model learns them (`unseen_values` counts them).
"""

import json
from pathlib import Path

import pandas as pd

from .load import APPS, CFG, DEFAULT, HW, REPOSITORY_ROOT, app_options, columns, load_table, DEFAULT_RESULTS
from .validation import CLANG_CUDA_FLAGS, flag_catalog


TRANSFERS = ("platform", "application")
DEFAULT_TRANSFER = "platform"

# Application properties: one JSON per application, extracted from its source code (properties/README.md)
DEFAULT_PROPERTIES = REPOSITORY_ROOT / "properties" / "GPT_6.2_Medium"
PROPERTY_FILES = {"llama.cpp": "llama"}
# Context column of an application property: hw.app:<property>
APPLICATION_FEATURE = "app:"


def application_features(application, properties=None):
    """{"app:<property>": value} of an application, from properties/<source>/<application>.json."""
    path = Path(properties or DEFAULT_PROPERTIES) / f"{PROPERTY_FILES.get(application, application)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"application properties of {application} missing: {path} "
                                f"(see properties/README.md, or pass --app-properties)")
    return {APPLICATION_FEATURE + name: value for name, value in json.loads(path.read_text()).items()}


def transferable_options(application):
    """Options that mean the same in every application: compiler flags and clang GPU flags."""
    catalog = flag_catalog(application)
    return (set(catalog.get("compiler", {})) | set(catalog.get("cuda_compiler", {}))
            | set(CLANG_CUDA_FLAGS))


def training_data(paths, application, *, applications=None, prompt=512, generate=128):
    """Runs of the other applications, the history of application transfer.

    paths: folders/ZIPs (default: the results folders of the other applications).
    applications: only these applications (default: all except the target).
    """
    others = [app for app in (applications or APPS) if app != application]
    if not others:
        raise ValueError(f"application transfer to {application} needs another application")
    paths = paths or [DEFAULT_RESULTS[app] for app in others if DEFAULT_RESULTS[app].exists()]
    if not paths:
        raise ValueError(f"application transfer to {application}: no results of {', '.join(others)} found; "
                         f"pass their result folders with --pretrain-data")
    table = load_table(paths, None, skip_invalid_json=True, prompt=prompt, generate=generate)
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


class CrossApplicationModel:
    """A performance model fitted on other applications, predicting the target application.

    model_type: any model constructor of MODEL_TYPES (e.g. seeded with random_state).
    Same interface as a pretrained model: predict_performance and values.
    """

    def __init__(self, model_type, application, properties=None):
        self.model_type = model_type
        self.application = application
        self.properties = properties
        self.features = application_features(application, properties)

    def training_table(self, table):
        """One table of all applications: compiler flags, hardware and application context."""
        frames = []
        for app, runs in table.groupby("application"):
            runs = app_options(runs)
            shared = [CFG + option for option in sorted(transferable_options(app)) if CFG + option in runs]
            frame = runs[["platform", "performance", *columns(runs, HW), *shared]].copy()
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

    def predict_performance(self, hardware, configs):
        # The target application's context; its own options are not among the model's options
        return self.model.predict_performance({**hardware, **self.features}, configs)


def describe_history(model):
    """One line for the log: what the pretrained model was fitted on."""
    if isinstance(model, CrossApplicationModel):
        return f"applications {', '.join(model.trained_on)} on {', '.join(model.platforms)}"
    return None
