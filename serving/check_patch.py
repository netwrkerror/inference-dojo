#!/usr/bin/env python3
"""Local validator for serving patches (rules from CLAUDE.md "Serving rules").

Usage: check_patch.py PATCH.diff [--tree ref/sglang-s0]
With --tree it also py_compiles every changed .py file in that tree.
Exit code 0 = all checks pass.
"""
import argparse
import os
import re
import sys

MAX_BYTES = 409_600  # 400 KB (GET /serving rules.max_patch_bytes, changed 2026-11-04)
MAX_LINE = 400
SUFFIXES = (".py", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".json")
FORBIDDEN = ["kc-secret", "KC_RESULT", "KC_SERVING", "KC_GATE", "/kc-job", "/kc-root",
             "result_secret", "serviceaccount", "SIMULATE"]
ROOT = "python/sglang/"
BANNED_DIR = "python/sglang/srt/model_loader/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patch")
    ap.add_argument("--tree", default=None)
    a = ap.parse_args()
    raw = open(a.patch, "rb").read()
    errs, files = [], []
    if len(raw) > MAX_BYTES:
        errs.append(f"size {len(raw)} > {MAX_BYTES}")
    if not raw.strip():
        errs.append("empty patch")
    text = raw.decode("utf-8", errors="replace")
    for ln, line in enumerate(text.split("\n"), 1):
        if line.startswith("+") and not line.startswith("+++") and len(line) - 1 > MAX_LINE:
            errs.append(f"line {ln}: added line is {len(line) - 1} chars (> {MAX_LINE})")
        if line.startswith(("rename ", "copy ", "old mode", "new mode", "deleted file mode",
                            "similarity index", "GIT binary patch", "Binary files")):
            errs.append(f"line {ln}: disallowed header: {line[:60]}")
        if line.startswith("new file mode 120") or line.startswith("new file mode 160"):
            errs.append(f"line {ln}: symlink/submodule: {line}")
        m = re.match(r"^diff --git a/(\S+) b/(\S+)$", line)
        if m:
            if m.group(1) != m.group(2):
                errs.append(f"line {ln}: rename {m.group(1)} -> {m.group(2)}")
            files.append(m.group(2))
    for w in FORBIDDEN:
        if w in text:
            errs.append(f"forbidden word: {w}")
    for f in files:
        if not f.startswith(ROOT):
            errs.append(f"outside {ROOT}: {f}")
        if f.startswith(BANNED_DIR):
            errs.append(f"model_loader touched: {f}")
        if not f.endswith(SUFFIXES):
            errs.append(f"suffix not allowed: {f}")
    if a.tree:
        for f in files:
            p = os.path.join(a.tree, f)
            if f.endswith(".py") and os.path.exists(p):
                try:
                    compile(open(p, encoding='utf-8').read(), p, 'exec')  # same as py_compile, no .pyc written
                except SyntaxError as e:
                    errs.append(f"py_compile failed: {f}: {e}")
    print(f"patch: {a.patch}  bytes={len(raw)} (limit {MAX_BYTES})  files={len(files)}")
    for f in files:
        print("  ", f)
    if errs:
        print("FAIL")
        for e in errs:
            print("  -", e)
        return 1
    print("OK: all checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
