#!/usr/bin/env python3
"""Timing and checking primitives live in _shared only, and an adapter judges a kernel in one function: a second
copy misses the next fix.

This happened: the clean L2 flush fix (ba1efd4) reached fi_harness.py but not the Atrex copy, the Atrex copy of
extract_triton_compile_metadata never learned to read ScratchSize, and the certified interval check (8b887b3)
reached one of the two Atrex functions that judge a kernel, so the search accepted what the re-test refused.
"""
import ast
import glob
import itertools
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_COPIED_LINES = 4  # shorter helpers are cheaper to repeat than to share
RULE_NAME = re.compile(r"_*(check|verify|compare)(_|$)")


def functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def body_key(node):
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    return ast.dump(ast.Module(body, []))


def rules_called(fn):
    """Names of the checks that fn calls itself. What its nested functions call is theirs."""
    names, todo = set(), list(ast.iter_child_nodes(fn))
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and RULE_NAME.match(node.func.id):
            names.add(node.func.id)
        todo.extend(ast.iter_child_nodes(node))
    return names


def violations(shared, adapters):
    """Both arguments map a file name to its source. Returns one line per duplicate or private primitive."""
    owners = {}
    found = []
    bodies = {}
    for name, src in sorted(shared.items()):
        tree = ast.parse(src)
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prev = owners.get(n.name)
                if prev is not None:
                    found.append(f"_shared/{name}:{n.lineno} redefines {n.name} already defined in _shared/{prev}")
                else:
                    owners[n.name] = name
        for fn in functions(tree):
            if fn.end_lineno - fn.lineno + 1 >= MIN_COPIED_LINES:
                first = bodies.setdefault(body_key(fn), (f"_shared/{name}", fn))
                if first != (f"_shared/{name}", fn):
                    found.append(f"_shared/{name}:{fn.lineno} {fn.name} duplicates {first[1].name} in {first[0]}:{first[1].lineno}")
    for name, src in sorted(adapters.items()):
        tree = ast.parse(src)
        for fn in functions(tree):
            if fn.name in owners:
                found.append(f"{name}:{fn.lineno} redefines {fn.name}; import it from _shared/{owners[fn.name]}")
            if fn.end_lineno - fn.lineno + 1 >= MIN_COPIED_LINES:
                first = bodies.setdefault(body_key(fn), (name, fn))
                if first[0] != name:
                    found.append(f"{name}:{fn.lineno} {fn.name} is a copy of {first[1].name} in {first[0]}; move it to a shared module")
            if any(inner is not fn for inner in functions(fn)):
                continue  # its nested functions are checked on their own
            text = ast.unparse(fn)
            if "sorted(" in text and "% 2" in text and "// 2" in text:
                found.append(f"{name}:{fn.lineno} {fn.name} computes a median; use exact_median_us")
            if "iter(lambda:" in text and "sha256" in text:
                found.append(f"{name}:{fn.lineno} {fn.name} hashes a file; use sha256_file")
        judges = [(fn, rules_called(fn)) for fn in sorted(functions(tree), key=lambda fn: fn.lineno)]
        for (a, rules_a), (b, rules_b) in itertools.combinations(judges, 2):
            both = rules_a & rules_b
            if len(both) >= 2:
                found.append(
                    f"{name}:{b.lineno} {b.name} judges a kernel on its own, like {a.name} ({', '.join(sorted(both))});"
                    " let both call one function"
                )
        for lit in (n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)):
            if "_TOKEN|" in lit.value:
                found.append(f"{name}:{lit.lineno} filters credentials itself; use strip_eval_secrets")
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            if call.func.attr == "_sleep":
                found.append(f"{name}:{call.lineno} calls cuda._sleep; use queue_stream_busy_guard")
            if call.func.attr == "sum" and any(k.arg == "out" for k in call.keywords):
                found.append(f"{name}:{call.lineno} flushes the cache itself; use flush_l2_readonly")
            if call.func.attr in ("zero_", "fill_") and "flush" in ast.unparse(call.func.value):
                found.append(f"{name}:{call.lineno} flushes with dirty writes; use flush_l2_readonly")
    return found


def read_all(pattern):
    paths = [p for p in glob.glob(os.path.join(HERE, "..", pattern)) if not os.path.basename(p).startswith("test_")]
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out[os.path.relpath(p, os.path.join(HERE, ".."))] = f.read()
    return out


class SingleDefinitionTest(unittest.TestCase):
    def test_adapters_have_no_private_copies(self):
        adapters = read_all("*_adapter/*.py")
        self.assertGreaterEqual(len(adapters), 6, sorted(adapters))
        shared = {os.path.basename(k): v for k, v in read_all("_shared/*.py").items()}
        self.assertEqual(violations(shared, adapters), [])

    def test_known_copies_are_caught(self):
        shared = {"karsi_py_eval.py": "def extract_triton_compile_metadata(mod):\n    return {}\n"}
        copied = "def {}(cases_arg):\n    ids = cases_arg.split(',')\n    ids = [int(i) for i in ids]\n    return ids\n"
        for source, want in (
            ("def extract_triton_compile_metadata(mod, cache_dir=''):\n    return 1\n", "redefines"),
            ("def main():\n    def extract_triton_compile_metadata(m):\n        return 1\n", "redefines"),
            ("torch.cuda._sleep(100_000)\n", "queue_stream_busy_guard"),
            ("torch.sum(flush, dim=0, out=sink)\n", "flush_l2_readonly"),
            ("flush_buf.zero_()\n", "dirty writes"),
            ("flush[0].fill_(42)\n", "dirty writes"),
            (copied.format("parse_ids"), "is a copy of"),
            ("def _exact_median(v):\n    o = sorted(v)\n    m = len(o) // 2\n    return o[m] if len(o) % 2 else (o[m - 1] + o[m]) / 2\n", "exact_median_us"),
            ("def digest(p):\n    h = hashlib.sha256()\n    for c in iter(lambda: p.read(65536), b''):\n        h.update(c)\n", "sha256_file"),
            ("SECRET = re.compile('(?:_KEY|_TOKEN|_SECRET)$')\n", "strip_eval_secrets"),
            ("def search(o):\n    return check_a(o) or compare_b(o)\ndef retest(o):\n    return check_a(o) or compare_b(o) or verify_c(o)\n", "let both call one function"),
        ):
            with self.subTest(source=source):
                got = violations(shared, {"a_adapter/x.py": copied.format("parse_case_ids"), "b_adapter/y.py": source})
                self.assertEqual(len(got), 1, got)
                self.assertIn(want, got[0])
        dup_shared = {"karsi_certified_check.py": copied.format("build_views") + "\n" + copied.format("build_views")}
        got_shared = violations(dup_shared, {})
        self.assertTrue(any("redefines build_views" in item for item in got_shared), got_shared)


if __name__ == "__main__":
    unittest.main()
