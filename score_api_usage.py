"""Score generated NumPy API calls and static signature compatibility without rerunning a model."""
import argparse
import ast
import inspect
import json
import re
import sys
import textwrap
from pathlib import Path

import eval_api_choice as base


def code_only(generated_text):
    """Code of a completion. The prompt already opens a ```python fence, so the completion is
    code up to the first (closing) fence; only a completion that reopens a fence first is
    taken from inside that new block."""
    reopened = re.match(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)(?:```|\Z)",
                        generated_text, re.DOTALL | re.IGNORECASE)
    return reopened.group(1) if reopened else generated_text.split("```", 1)[0]


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


# Spellings of a library's root module that the prompt gives no way to tell apart (it has no
# import line). One entry per library; an API of a library not listed here is matched by its
# canonical name and the file's own alias_dict only.
MODULE_SPELLINGS = {"numpy": ("np", "numpy")}


def module_spellings(canonical):
    """`numpy.random.rand` -> `np.random.rand`, `numpy.random.rand`. Bare names such as `all`
    are never added (only via alias_dict), so Python's builtin `all(...)` is not numpy.all."""
    root, dot, rest = canonical.partition(".")
    return [f"{module}{dot}{rest}" for module in MODULE_SPELLINGS.get(root, (root,))]


def generated_api(generated_text, aliases, scope):
    code = code_only(generated_text)
    selected = base.first_statement(code) if scope == "first" else code
    try:
        tree = ast.parse(textwrap.dedent(selected))
    except SyntaxError:
        tree = None
    if tree is not None:
        calls = sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)),
                       key=lambda node: (node.lineno, node.col_offset))
        for node in calls:
            name = dotted_name(node.func)
            if name in aliases:
                return aliases[name], node
        return None, None
    for match in base.CALL_RE.finditer(selected):
        name = match.group(1) + match.group(2)
        if name in aliases:
            return aliases[name], call_at(selected, match.start())
    return None, None


def call_at(text, start):
    """The call that begins at `start`, parsed on its own: a line such as `if np.prod(a) > 0:`
    does not parse as a whole, but `np.prod(a)` does. The first `)` at which the text from
    `start` parses closes the call; None if the call is never closed (cut off)."""
    end = text.find(")", start)
    while end >= 0:
        try:
            node = ast.parse(text[start:end + 1], mode="eval").body
        except (SyntaxError, ValueError):
            end = text.find(")", end + 1)
            continue
        return node if isinstance(node, ast.Call) else None
    return None


def parse_signature(signature_text):
    left = signature_text.find("(")
    right = signature_text.rfind(")")
    if left < 0 or right <= left:
        raise ValueError(f"invalid signature: {signature_text}")
    params_text = signature_text[left + 1:right]
    arguments = ast.parse(f"def f({params_text}):\n    pass\n").body[0].args
    parameters = []
    positional = arguments.posonlyargs + arguments.args
    required = len(positional) - len(arguments.defaults)
    for index, arg in enumerate(positional):
        kind = (inspect.Parameter.POSITIONAL_ONLY if index < len(arguments.posonlyargs)
                else inspect.Parameter.POSITIONAL_OR_KEYWORD)
        default = inspect.Parameter.empty if index < required else None
        parameters.append(inspect.Parameter(arg.arg, kind, default=default))
    if arguments.vararg:
        parameters.append(inspect.Parameter(arguments.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        value = inspect.Parameter.empty if default is None else None
        parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=value))
    if arguments.kwarg:
        parameters.append(inspect.Parameter(arguments.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(parameters)


def bind_call(call, signature):
    if call is None:
        return False
    known_args = [object() for arg in call.args if not isinstance(arg, ast.Starred)]
    keyword_names = [keyword.arg for keyword in call.keywords if keyword.arg is not None]
    if len(keyword_names) != len(set(keyword_names)):
        return False
    known_kwargs = {name: object() for name in keyword_names}
    has_star_args = any(isinstance(arg, ast.Starred) for arg in call.args)
    has_star_kwargs = any(keyword.arg is None for keyword in call.keywords)
    max_extra_args = len(signature.parameters) + 1 if has_star_args else 0
    for extra_args in range(max_extra_args + 1):
        args = known_args + [object()] * extra_args
        try:
            partial = signature.bind_partial(*args, **known_kwargs)
        except TypeError:
            continue
        kwargs = dict(known_kwargs)
        if has_star_kwargs:
            for parameter in signature.parameters.values():
                if (parameter.default is inspect.Parameter.empty
                        and parameter.name not in partial.arguments
                        and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                               inspect.Parameter.KEYWORD_ONLY)):
                    kwargs[parameter.name] = object()
        try:
            signature.bind(*args, **kwargs)
        except TypeError:
            continue
        else:
            return True
    return False


def score_signature(call, milestone, api):
    states = {state["name"]: state for state in milestone["api_states"]}
    return any(bind_call(call, parse_signature(text)) for text in states[api]["signatures"])


def load_stage_rows(stages_dir, stage_names):
    rows = {}
    for stage in stage_names:
        path = stages_dir / f"{stage}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows[stage] = {row["sample_id"]: row for split in base.SPLITS for row in data[split]}
    return rows


def score_records(records, stages_dir, migration_path, scope="first"):
    evolution = json.loads(migration_path.read_text(encoding="utf-8"))
    mappings = {mapping["mapping_id"]: mapping for mapping in evolution}
    stage_names = sorted({stage for record in records for stage in record["stages"]},
                         key=lambda stage: int(stage[1:]))
    stage_rows = load_stage_rows(stages_dir, stage_names)
    summary = {"stages": {stage: {} for stage in stage_names}}
    for record in records:
        for stage in record["stages"]:
            row = stage_rows[stage][record["sample_id"]]
            deprecated_apis = row["deprecated_api"]
            replacement_api = row["replacement_api"]
            expected_apis = deprecated_apis if row["side"] == "O" else [replacement_api]
            aliases = {name: canonical for name, canonical in row["alias_dict"].items()
                       if canonical in deprecated_apis or canonical == replacement_api}
            for deprecated_api in deprecated_apis:
                aliases[deprecated_api] = deprecated_api
            aliases[replacement_api] = replacement_api
            for canonical in (*deprecated_apis, replacement_api):
                for spelling in module_spellings(canonical):
                    aliases.setdefault(spelling, canonical)
            gold_name = row["api_call"].partition("(")[0].strip()
            if gold_name not in aliases and len(expected_apis) == 1:
                aliases[gold_name] = expected_apis[0]
            actual_api, call = generated_api(record["generated_text"], aliases, scope)
            counts = summary["stages"][stage].setdefault(
                row["side"], {"n": 0, "correct_api": 0, "signature_match": 0})
            counts["n"] += 1
            if actual_api in expected_apis:
                counts["correct_api"] += 1
                mapping = mappings[row["mapping_id"]]
                milestone = next(m for m in mapping["milestones"]
                                 if m["version"] == row["milestone"])
                if score_signature(call, milestone, actual_api):
                    counts["signature_match"] += 1
    return summary


def write_scores(records, out_dir, stages_dir, migration_path, scope="first"):
    summary = score_records(records, stages_dir, migration_path, scope)
    (out_dir / "api_metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for old_name in ("api_choice_summary.json", "api_metrics_records.json"):
        (out_dir / old_name).unlink(missing_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on a Windows (cp1252) console
    for stage, block in summary["stages"].items():
        print(f"{stage}:")
        for side in ("O", "U"):
            if side in block:
                counts = block[side]
                print(f"- {side}: đúng API {counts['correct_api']}/{counts['n']}; "
                      f"khớp chữ ký của mốc {counts['signature_match']}/{counts['n']}.")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True,
                    help="generations.json or a directory containing it")
    ap.add_argument("--stages-dir", type=Path, default=base.HERE / "data" / "stages")
    ap.add_argument("--migration", type=Path, default=base.MIGRATION)
    ap.add_argument("--scope", choices=("first", "all"), default="first")
    args = ap.parse_args()
    input_path = args.input / "generations.json" if args.input.is_dir() else args.input
    records = json.loads(input_path.read_text(encoding="utf-8"))
    out_dir = input_path.parent
    write_scores(records, out_dir, args.stages_dir, args.migration, args.scope)


if __name__ == "__main__":
    main()
