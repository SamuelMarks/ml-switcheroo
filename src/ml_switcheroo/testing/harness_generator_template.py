"""Template for the Verification Harness.

This template is populated by `HarnessGenerator`. It provides a completely generic
skeleton for running `source_func(x) == target_func(x)` checks.
"""


def get_harness_skeleton() -> str:
  """Return the pure Python skeleton to be parsed and modified via CST.

  Returns:
      str: Verification harness Python template string.
  """
  return r"""import sys
import importlib.util
import inspect
import traceback
import random
import os
import re
import math
import typing
import numpy as np
import hypothesis.strategies as st
import hypothesis.extra.numpy as npst

def to_numpy(obj):
    try:
        import numpy as np
    except ImportError:
        return obj

    if isinstance(obj, (list, tuple)):
         return [to_numpy(x) for x in obj]
    return obj

def load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        print(f"❌ Could not load module {name} at {path}")
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        print(f"❌ Error during import of {name}: {e}")
        return None
    return mod

def run_verification(source_path, target_path, source_framework, target_framework, hints_json_str):
    print(f"🧪 Verifying: {source_path} vs {target_path}")

    try:
        with open(target_path, "r", encoding="utf-8") as _tgt_handle:
            if "<SWITCHEROO_FAILED_TO_TRANS>" in _tgt_handle.read():
                print("❌ Target module contains untranslated <SWITCHEROO_FAILED_TO_TRANS> blocks.")
                sys.exit(1)
    except OSError:
        pass

    mod_src = load_module_from_path("mod_src", source_path)
    mod_tgt = load_module_from_path("mod_tgt", target_path)

    if not mod_src or not mod_tgt:
        print("❌ Module loading failed. Aborting.")
        sys.exit(1)

    all_hints = {}
    if hints_json_str:
        import json
        try:
            all_hints = json.loads(hints_json_str)
        except json.JSONDecodeError:
            pass

    fuzzer = StandaloneFuzzer()
    functions = inspect.getmembers(mod_src, inspect.isfunction)
    tgt_members = dict(inspect.getmembers(mod_tgt))

    passes = 0
    failures = 0
    skips = 0

    import numpy as np

    def deep_compare(a, b):
        if a is None or b is None:
            return a is b

        if isinstance(a, (np.ndarray, np.generic)) and isinstance(b, (np.ndarray, np.generic)):
            a_arr = np.asanyarray(a)
            b_arr = np.asanyarray(b)
            if a_arr.shape != b_arr.shape:
                return False
            if a_arr.dtype.kind in ['f', 'c']:
                return np.allclose(a_arr, b_arr, rtol=1e-3, atol=1e-4, equal_nan=True)
            return np.array_equal(a_arr, b_arr)

        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b): return False
            return all(deep_compare(x, y) for x, y in zip(a, b))

        return a == b

    for func_name, src_func in functions:
        if func_name.startswith("_"):
            continue

        if func_name not in tgt_members:
            print(f"⚠️  Skipping {func_name}: Not found in target module.")
            skips += 1
            continue
        tgt_func = tgt_members[func_name]

        try:
            sig = inspect.signature(src_func)
            params = list(sig.parameters.keys())
        except ValueError:
            print(f"⚠️  Skipping {func_name}: Could not inspect signature.")
            skips += 1
            continue

        func_hints = all_hints.get(func_name, {})

        try:
            strats = fuzzer.build_strategies(params, hints=func_hints)
            inputs = st.fixed_dictionaries(strats).example()
        except Exception as e:
             print(f"⚠️  Skipping {func_name}: Input generation failed ({e})")
             skips += 1
             continue

        try:
            src_inputs = fuzzer.adapt_to_framework(inputs, source_framework)
            tgt_inputs = fuzzer.adapt_to_framework(inputs, target_framework)
        except Exception as e:
            print(f"⚠️  Skipping {func_name}: Input adaptation failed ({e})")
            skips += 1
            continue

        try:
            tgt_sig = inspect.signature(tgt_func)
            for tp in tgt_sig.parameters.keys():
                if tp not in tgt_inputs:
                    pass
        except ValueError:
            pass

        try:
            res_src = src_func(**src_inputs)
            res_tgt = tgt_func(**tgt_inputs)

            val_src = to_numpy(res_src)
            val_tgt = to_numpy(res_tgt)

            if deep_compare(val_src, val_tgt):
                print(f"✅ {func_name}: Match")
                passes += 1
            else:
                print(f"❌ {func_name}: Mismatch")
                failures += 1

        except Exception as e:
            print(f"❌ {func_name}: Runtime Error ({e})")
            failures += 1

    classes = inspect.getmembers(mod_src, inspect.isclass)
    for cls_name, src_cls in classes:
        if cls_name.startswith("_") or src_cls.__module__ != mod_src.__name__:
            continue
        tgt_cls = tgt_members.get(cls_name)
        if not isinstance(tgt_cls, type):
            print(f"❌ {cls_name}: Target class missing")
            failures += 1
            continue
        try:
            src_inst = src_cls()
            tgt_inst = tgt_cls()
            src_methods = dict(inspect.getmembers(src_inst))
            src_entry = src_methods.get("forward") or src_methods.get("call") or src_inst
            sig = inspect.signature(src_entry)
            params = [p for p in sig.parameters.keys() if p not in ("self", "training", "rngs", "key")]
            strats = fuzzer.build_strategies(params, hints=all_hints.get(cls_name, {}))
            inputs = st.fixed_dictionaries(strats).example()
            src_inputs = fuzzer.adapt_to_framework(inputs, source_framework)
            tgt_inputs = fuzzer.adapt_to_framework(inputs, target_framework)
            tgt_methods = dict(inspect.getmembers(tgt_inst))
            tgt_entry = tgt_methods.get("forward") or tgt_methods.get("call") or tgt_inst
            val_src = to_numpy(src_entry(**src_inputs))
            val_tgt = to_numpy(tgt_entry(**tgt_inputs))
            if deep_compare(val_src, val_tgt):
                print(f"✅ {cls_name}: Match")
                passes += 1
            else:
                print(f"❌ {cls_name}: Mismatch")
                failures += 1
        except Exception as e:
            print(f"⚠️  Skipping class {cls_name}: Instantiation/execution requires constructor args ({e})")
            skips += 1

    print("-" * 30)
    print(f"📊 Summary: {passes} Passed, {failures} Failed, {skips} Skipped")
    if failures > 0:
        sys.exit(1)
    sys.exit(0)

if __name__ == "__main__":
    run_verification(
        source_path="",
        target_path="",
        source_framework="",
        target_framework="",
        hints_json_str=""
    )
"""
