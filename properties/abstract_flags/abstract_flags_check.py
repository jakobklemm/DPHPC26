"""Check the abstract flag files of all applications against the schema, flags.json and the measured builds.

    python properties/abstract_flags/abstract_flags_check.py properties/abstract_flags/<model>

Per application: options or values the file names that flags.json does not know (typos), options of flags.json
that are neither mapped nor listed as unmapped, and for every abstract flag the values the measured builds get
(rules of ml/concepts.py included, as the transfer model sees them); a flag with a single value says nothing.
Then the table abstract flag x application: only flags of two or more applications can transfer.
"""

import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ml.concepts import CONCEPT, CPU_ARCH, concepts, read_abstract_flags, read_schema, settings_options  # noqa: E402

from properties.abstract_flags.abstract_flags_prompt import merge  # noqa: E402

SCHEMA = HERE / "abstract_flags_schema.json"
COMPILER_GROUPS = {"compiler", "cuda_compiler"}
# File name (= folder of flags.json) -> application name of the measured runs
DATA_NAME = {"llama": "llama.cpp"}


def flag_options(flags):
    """{option: (group, {values})} of a flags.json (nested groups)."""
    found = {}

    def walk(data, group):
        for key, value in data.items():
            if isinstance(value, list) and key != "invalid_combinations":
                found.setdefault(key, (group, set()))[1].update(str(v) for v in value)
            elif isinstance(value, dict):
                walk(value, group or key)

    walk(flags, None)
    return found


def settings_pairs(settings):
    """(option, value) pairs a settings object names."""
    if isinstance(settings, list):
        return [pair for one in settings for pair in settings_pairs(one)]
    return [(option, str(value)) for option, wanted in settings.items()
            for value in (wanted if isinstance(wanted, list) else [wanted])]


def entry_pairs(entry):
    pairs = settings_pairs(entry.get("requires", {})) + settings_pairs(entry.get("unless", []))
    return pairs + [pair for settings in entry["values"].values() for pair in settings_pairs(settings)]


def default_conditions(entry):
    """(option, {values}) of every condition of an entry that accepts "default"."""
    def walk(settings):
        if isinstance(settings, list):
            for one in settings:
                yield from walk(one)
        else:
            for option, wanted in settings.items():
                wanted = {str(v) for v in (wanted if isinstance(wanted, list) else [wanted])}
                if "default" in wanted:
                    yield option, wanted
    yield from walk(entry.get("requires", {}))
    yield from walk(entry.get("unless", []))
    for settings in entry["values"].values():
        yield from walk(settings)


def file_problems(path, abstract, flags, data_options):
    """Options and values of the file that flags.json and the data do not know, and undecided options."""
    known = flag_options(flags)
    known[CPU_ARCH] = (None, {"x86", "arm", "power"})
    known.setdefault("gpu_compiler", (None, {"nvcc", "clang"}))
    entries, unmapped = abstract["flags"], abstract["unmapped"]
    problems = []
    for name, entry in entries.items():
        for option, value in entry_pairs(entry):
            if option not in known and option not in data_options:
                problems.append(f"{name}: option {option} is not in flags.json")
            elif option in known and value != "default" and value not in known[option][1] \
                    and value not in data_options.get(option, set()):
                problems.append(f"{name}: {option}={value} is not a value of flags.json")

        for option, wanted in default_conditions(entry):
            seen = data_options.get(option)
            if seen and not wanted & seen:
                problems.append(f"{name}: {option} in {sorted(wanted)} matches no build: the builds record "
                                f"{option} as {sorted(seen)} (an option that is not passed with its default value)")
        if not entry.get("evidence"):
            problems.append(f"{name}: no evidence")
    mapped = {option for entry in entries.values()
              for option in settings_options(entry.get("requires", {})) | {o for o, _ in entry_pairs(entry)}}
    undecided = [option for option, (group, values) in known.items()
                 if option != CPU_ARCH and group not in COMPILER_GROUPS and len(values) > 1 and option not in mapped
                 and option not in unmapped]
    if undecided:
        problems.append(f"neither mapped nor unmapped: {', '.join(undecided)}")
    return problems


def build_configs(application):
    """The measured builds of an application as [(hardware, {option: value})], None if there are no runs."""
    from ml.load import HW, app_options, columns, load_table, strip
    from ml.models.common import configs
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            table = load_table(app=application, skip_invalid_json=True)
    except Exception as error:  # no results folder, unreadable runs
        print(f"  (no measured builds of {application}: {error})")
        return None
    table = app_options(table[table.application == application])
    hardware = [{strip(c): v for c, v in row.items()} for _, row in table[columns(table, HW)].iterrows()]
    return list(zip(hardware, configs(table))) if len(table) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="properties/abstract_flags/<model>")
    parser.add_argument("--schema", default=SCHEMA)
    parser.add_argument("--no-data", action="store_true", help="only check the files, not the measured builds")
    args = parser.parse_args()

    schema = read_schema(args.schema)
    table = {}  # abstract flag -> {application: "value:count ..."}
    for path in sorted(Path(args.folder).glob("*.json")):
        name = path.stem
        print(f"== {name} ({path})")
        try:
            abstract = read_abstract_flags(path, schema)
        except ValueError as error:
            print(f"  INVALID: {error}")
            continue
        flags = {}
        for flags_path in [ROOT / name / "flags.json", *sorted((ROOT / name).glob("flags-*.json"))]:
            if flags_path.is_file():
                merge(flags, json.loads(flags_path.read_text()))
        builds = None if args.no_data else build_configs(DATA_NAME.get(name, name))
        data_options = {}
        for _, config in builds or []:
            for option, value in config.items():
                data_options.setdefault(option, set()).add(str(value))
        entries = abstract["flags"]
        for problem in dict.fromkeys(file_problems(path, abstract, flags, data_options)):
            print(f"  ! {problem}")
        if not builds:
            for flag in entries:
                table.setdefault(flag, {})[name] = "(no data)"
            continue
        counts = {}
        for hardware, config in builds:
            values = concepts(config, abstract, hardware)
            for flag in set(schema) | set(entries):
                counts.setdefault(flag, Counter())[values.get(CONCEPT + flag, "-")] += 1
        print(f"  {len(builds)} builds; per abstract flag: value:builds ('-': no value), * from the file")
        for flag, count in sorted(counts.items()):
            if set(count) == {"-"}:
                continue
            varies = len([value for value in count if value != "-"]) > 1
            text = " ".join(f"{value}:{n}" for value, n in count.most_common())
            print(f"  {'*' if flag in entries else ' '} {flag:28s} {text}{'' if varies else '   (never varies)'}")
            table.setdefault(flag, {})[name] = text if varies else f"({text})"
    apps = sorted({app for row in table.values() for app in row})
    print("\n== abstract flag x application (values that vary; in parentheses: a single value, no information)")
    for flag in sorted(table, key=lambda f: (-sum(not v.startswith("(") for v in table[f].values()), f)):
        varying = sum(not value.startswith("(") for value in table[flag].values())
        print(f"{flag:28s} {varying} apps  " + " | ".join(f"{app}: {table[flag].get(app, '')}" for app in apps
                                                             if app in table[flag]))


if __name__ == "__main__":
    main()
