"""Run tests/test_fast_query.py without pytest (the env has no pytest).

Provides a minimal `pytest` stub (mark.skipif / fixture) and executes every
test_* function, injecting the module-level `ctx` fixture.
"""
import importlib.util
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, os.path.join(REPO, "tools"))


def _make_stub():
    m = types.ModuleType("pytest")

    class _Mark:
        def skipif(self, cond, reason=""):
            def deco(fn):
                fn.__skip__ = bool(cond)
                fn.__reason__ = reason
                return fn
            return deco

    m.mark = _Mark()

    def fixture(scope="module"):
        def deco(fn):
            fn.__fixture__ = True
            fn.__scope__ = scope
            return fn
        return deco

    m.fixture = fixture
    return m


def main():
    sys.modules.setdefault("pytest", _make_stub())
    spec = importlib.util.spec_from_file_location(
        "test_fast_query", os.path.join(REPO, "tests", "test_fast_query.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx_fn = getattr(mod, "ctx")
    ctx = ctx_fn()          # module scope fixture
    ok = fail = skip = 0
    for name in sorted(dir(mod)):
        if not name.startswith("test_"):
            continue
        fn = getattr(mod, name)
        if getattr(fn, "__skip__", False):
            print(f"SKIP {name}: {getattr(fn, '__reason__', '')}")
            skip += 1
            continue
        try:
            if fn.__code__.co_argcount == 1:
                fn(ctx)
            else:
                fn()
            print(f"PASS {name}")
            ok += 1
        except Exception as e:
            print(f"FAIL {name}: {repr(e)[:400]}")
            fail += 1
    print(f"SUMMARY pass={ok} fail={fail} skip={skip}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
