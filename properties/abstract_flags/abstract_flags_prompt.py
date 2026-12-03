"""Print the abstract build flags prompts of properties/ABSTRACT_FLAGS_PROMPT.md.

    python properties/abstract_flags/abstract_flags_prompt.py llama
    python properties/abstract_flags/abstract_flags_prompt.py myapp --flags myapp/flags.json --source "Use the ... at commit <sha>. <url>"
    python properties/abstract_flags/abstract_flags_prompt.py --review properties/abstract_flags/<model>

One application: fills the template with the application's source, its flags.json and the abstract flag schema.
--review: the review of all application files of a folder together, with the output of abstract_flags_check.py.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "ABSTRACT_FLAGS_PROMPT.md"
SCHEMA = HERE / "abstract_flags_schema.json"
CHECK = HERE / "abstract_flags_check.py"

# The source of the measured builds (same commits as the application properties, properties/README.md)
SOURCES = {
    "llama": "Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.\n"
             "https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22\n"
             "The GGML_VK_* options are environment variables of the benchmark run: \"1\" sets the variable, "
             "\"0\" leaves it unset (the same as \"default\").",
    "gromacs": "Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.\n"
               "https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2",
    "milc": "Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.\n"
            "https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997\n"
            "GPU builds use QUDA at commit af7e15080e247795ef076b6d9284478755a9a683 (the QUDA_* options, "
            "the \"quda\" group of flags.json, and MILC's WANTQUDA/GPU_* switches).\n"
            "https://github.com/lattice/quda/tree/af7e15080e247795ef076b6d9284478755a9a683",
    "warpx": "Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.\n"
             "https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6\n"
             "The AMReX_* options belong to AMReX, which WarpX fetches; use the AMReX version its CMake "
             "configuration pins at this commit.",
}


def template(heading):
    """The ```text block of a section of ABSTRACT_FLAGS_PROMPT.md."""
    text = TEMPLATE.read_text()
    section = text[text.index(f"## {heading}"):]
    block = re.search(r"```text\n(.*?)\n```", section, re.S)
    if block is None:
        raise SystemExit(f"no template block under \"## {heading}\" in {TEMPLATE}")
    return block.group(1)


def merge(into, other):
    """Union of two flags.json documents: groups merged, value lists joined in order."""
    for key, value in other.items():
        if key not in into:
            into[key] = value
        elif isinstance(value, dict) and isinstance(into[key], dict):
            merge(into[key], value)
        elif isinstance(value, list) and isinstance(into[key], list):
            into[key] += [v for v in value if v not in into[key]]
    return into


def flags_text(application, flags=None):
    """flags.json of an application, merged with its variants (flags-*.json: other machines and
    compilers) that the measured builds also come from; or the given file alone."""
    paths = [Path(flags)] if flags else [ROOT / application / "flags.json",
                                         *sorted((ROOT / application).glob("flags-*.json"))]
    if not paths[0].is_file():
        raise SystemExit(f"flags.json of {application} missing: {paths[0]} (pass --flags)")
    merged = {}
    for path in paths:
        merge(merged, json.loads(path.read_text()))
    return json.dumps(merged, indent=2)


def prompt(application, flags=None, source=None, schema=SCHEMA):
    source = source or SOURCES.get(application)
    if source is None:
        raise SystemExit(f"no source known for {application}: pass --source")
    return (template("Template (one application)").replace("{SOURCE}", source.strip())
            .replace("{FLAGS}", flags_text(application, flags))
            .replace("{SCHEMA}", Path(schema).read_text().strip()))


def review_prompt(folder, schema=SCHEMA):
    """The review of all application files of a folder (file name = application, as SOURCES)."""
    one = template("Template (one application)")
    rules = one[one.index("Settings:"):one.index("Example for a fictional application")].strip()
    files = sorted(Path(folder).glob("*.json"))
    if not files:
        raise SystemExit(f"no application files in {folder}")
    applications = []
    for path in files:
        source = SOURCES.get(path.stem, "(source: see the file's \"source\")")
        applications.append(f'<application name="{path.stem}">\n{source.strip()}\n'
                            f'<flags.json>\n{flags_text(path.stem)}\n</flags.json>\n'
                            f'<file path="{path}">\n{path.read_text().strip()}\n</file>\n</application>')
    check = subprocess.run([sys.executable, str(CHECK), str(folder), "--schema", str(schema)],
                           capture_output=True, text=True, cwd=ROOT)
    return (template("Review template (all applications)").replace("{SCHEMA}", Path(schema).read_text().strip())
            .replace("{RULES}", rules).replace("{APPLICATIONS}", "\n\n".join(applications))
            .replace("{CHECK}", check.stdout.strip() or check.stderr.strip()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("application", nargs="?", help=f"{', '.join(SOURCES)} or a new application")
    parser.add_argument("--flags", help="its flags.json (default: <application>/flags.json merged with flags-*.json)")
    parser.add_argument("--source", help="which source to analyze (repository, commit, URL)")
    parser.add_argument("--schema", default=SCHEMA, help="abstract flag schema")
    parser.add_argument("--review", metavar="FOLDER", help="review all application files of this folder together")
    args = parser.parse_args()
    if args.review:
        print(review_prompt(args.review, args.schema))
    elif args.application:
        print(prompt(args.application, args.flags, args.source, args.schema))
    else:
        parser.error("give an application or --review FOLDER")
