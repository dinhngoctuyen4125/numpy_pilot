"""Copy data/stages to data/stages_new, adding `probing_input_new` to every sample.

`probing_input` ends right before the line that holds the API call. `probing_input_new` extends it
along that line up to the API's module prefix: for a call written X.Y.Z it ends after `X.`, e.g.
    "        assert np.alltrue(prod0 == prod1)"  ->  probing_input + "        assert np."
A call written without a module (`alltrue(...)`) is cut right before its name.

    python build_stages_new.py [--src data/stages] [--out data/stages_new]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from build_numpy_pilot import call_name

HERE = Path(__file__).resolve().parent


def extend_probing_input(sample):
    """-> (probing_input_new, case). `case` names what happened, for the report."""
    function, probing_input = sample["function"], sample["probing_input"]
    if not function.startswith(probing_input):
        return probing_input, "function does not start with probing_input"
    rest = function[len(probing_input):]
    name = call_name(sample["api_call"])  # as written in the code, e.g. `numpy.all`
    # the same shape CALL_RE uses: not a method on something else, optional blanks before `(`
    call = re.search(r"(?<![\w.])" + re.escape(name) + r"[\s\\]*\(", rest)
    if call is None:
        return probing_input, "call name not found after probing_input"
    root, dot, _ = name.partition(".")
    cut = call.start() + (len(root) + 1 if dot else 0)  # after `X.`; before the name if no `X.`
    return probing_input + rest[:cut], "with module prefix" if dot else "bare name"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=HERE / "data" / "stages")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "stages_new")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seen = {}
    for path in sorted(args.src.glob("T*.json"), key=lambda p: int(p.stem[1:])):
        data = json.loads(path.read_text(encoding="utf-8"))
        for split in ("train", "valid", "test"):
            for sample in data[split]:
                if sample["sample_id"] not in seen:
                    seen[sample["sample_id"]] = extend_probing_input(sample)
                sample["probing_input_new"] = seen[sample["sample_id"]][0]
        (args.out / path.name).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"{len(seen)} unique samples:", dict(Counter(case for _, case in seen.values())))
    for sample_id, (_, case) in seen.items():
        if case not in ("with module prefix", "bare name"):
            print(f"  {sample_id}: {case}")


if __name__ == "__main__":
    main()
