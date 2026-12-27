"""Explicit steps for reconstructing the model pools and analyses."""
import argparse
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from public_runtime import (artifact, complete_artifact, digest, load, new_artifact,
                            package_root, record, verify_bank)
from data_access import prepare
from release_audit import audit


STEPS = ("trees", "comparison", "pairs", "bridge", "neural", "transfer", "composite",
         "nearby", "screen", "passive", "margin")
PARENTS = {"trees": (), "neural": (), "comparison": ("trees",), "pairs": ("trees",),
           "bridge": ("trees", "comparison"), "transfer": ("neural",),
           "composite": ("trees", "comparison"), "nearby": ("trees",),
           "screen": ("trees", "comparison", "composite"),
           "passive": ("trees", "neural"), "margin": ("trees", "neural")}


def files(folder):
    return {p.relative_to(folder).as_posix(): digest(p)
            for p in sorted(folder.rglob("*")) if p.is_file() and p != folder/"inventory.json"}


def dependencies(step, inputs):
    bound = ({k: v for k, v in inputs.items() if k.startswith("EPF/")}
             if step in ("neural", "transfer") else dict(inputs))
    for parent in PARENTS[step]:
        inventory = artifact(ROOT, parent)/"inventory.json"
        bound["computed/"+parent] = digest(inventory)
    return bound


def verify(step, inputs):
    folder = artifact(ROOT, step)
    info = load(folder/"inventory.json")
    expected = dependencies(step, inputs)
    if (info.get("format") != "planning-artifact-v1" or info["name"] != step
            or info["inputs"] != expected or info["index_sha256"] != digest(folder/"index.json")):
        raise ValueError("inconsistent output inventory for "+step)
    if step in ("trees", "neural"):
        from model_bank import TASKS
        from neural_bank import MARKETS
        verify_bank(ROOT, step, TASKS if step == "trees" else MARKETS, expected)
        extra = {p.name: digest(p) for p in folder.iterdir()
                 if p.is_file() and p.name != "inventory.json"}
    else:
        extra = files(folder)
    if extra != info["outputs"]:
        raise ValueError("changed output files for "+step)
    print("Verified", step)


def reconstruct(step, inputs, only_check):
    from threadpoolctl import threadpool_limits
    import model_bank
    import neural_bank
    import main_check
    import pair_check
    import transfer
    import bridge
    import composite
    import nearby
    import rank_screen
    import margin_design
    import passive_all
    modules = {"trees": model_bank, "comparison": main_check, "pairs": pair_check,
               "bridge": bridge, "neural": neural_bank, "transfer": transfer,
               "composite": composite, "nearby": nearby, "screen": rank_screen,
               "passive": passive_all, "margin": margin_design}
    for parent in PARENTS[step]:
        verify(parent, inputs)
    if step == "screen":
        from screen_contract import verify_identities
        verify_identities(ROOT/"artifacts")
    if only_check:
        verify(step, inputs)
        return
    if shutil.disk_usage(ROOT).free < 3*2**30:
        raise OSError("keep at least 3 GiB of free disk space")
    if artifact(ROOT, step).exists():
        raise FileExistsError("use a fresh copy of the package for a new "+step+" experiment")
    if step == "composite":
        inputs_dir = artifact(ROOT, "comparison")
        owners = [inputs_dir/task/f"owner_{j:02d}.npz"
                  for task in model_bank.TASKS for j in range(model_bank.NSOURCE)]
        if not (inputs_dir/"resamples.npz").is_file() or not all(p.is_file() for p in owners):
            raise ValueError("the composite analysis requires complete paired comparisons")
    with threadpool_limits(limits=1):
        checks = {"trees": model_bank.tests, "neural": neural_bank.tests,
                  "comparison": main_check.tests, "pairs": pair_check.self_test,
                  "bridge": bridge.harness, "transfer": transfer.harness,
                  "composite": composite.self_test, "nearby": nearby.self_test,
                  "screen": rank_screen.self_test, "passive": passive_all.self_test,
                  "margin": margin_design.tests}
        checks[step]()
        if step == "comparison":
            main_check.self_test()
        if step == "bridge":
            bridge.self_test()
        out = new_artifact(ROOT, step)
        if step in ("composite", "nearby", "screen", "passive", "margin"):
            result = modules[step].run(out, ROOT/"artifacts")
        else:
            result = modules[step].run(out)
    info = complete_artifact(ROOT, step, dependencies(step, inputs))
    if step in ("trees", "neural"):
        info["outputs"] = {p.name: digest(p) for p in out.iterdir()
                           if p.is_file() and p.name != "inventory.json"}
    else:
        info["outputs"] = files(out)
    record(out/"inventory.json", info)
    verify(step, inputs)
    print(result)


def main():
    if not __debug__:
        raise RuntimeError("use Python without optimization flags")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("smoke", "audit", "fetch", "inputs")+STEPS)
    parser.add_argument("--energy-only", action="store_true", help="fetch or check four markets only")
    parser.add_argument("--verify-only", action="store_true", help="validate an existing output stage")
    args = parser.parse_args()
    if args.energy_only and args.step not in ("fetch", "inputs"):
        parser.error("--energy-only applies to fetch and inputs")
    if args.verify_only and args.step not in STEPS:
        parser.error("--verify-only needs a named output stage")
    audit(ROOT)
    if args.step == "audit":
        return
    if args.step == "smoke":
        from smoke import run_checks
        run_checks()
        return
    energy = args.energy_only or args.step in ("neural", "transfer")
    inputs = prepare(package_root(ROOT), energy_only=energy, download=args.step == "fetch")
    print("Verified", len(inputs), "input files")
    if args.step in STEPS:
        reconstruct(args.step, inputs, args.verify_only)


if __name__ == "__main__":
    main()
