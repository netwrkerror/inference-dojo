#!/usr/bin/env bash
# Build serving/h1/patch.diff (the scored H1 patch) from the edited SGLang copy.
# Excludes the FA4 compile-timing hook, which ships only in patch_with_s0.diff.
# Usage: serving/h1/make_patch.sh [out.diff]   (run from anywhere; default out = serving/h1/patch.diff)
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
tree="$root/ref/sglang-h1"
out="${1:-$root/serving/h1/patch.diff}"
fa4_hook="python/sglang/kernels/ops/attention/flash_attn/cute/interface.py"

cd "$tree"
# Intent-to-add makes new files show up in git diff; undone below so the tree's index is unchanged.
new_files=$(git ls-files --others --exclude-standard -- python/sglang)
[ -n "$new_files" ] && git add -N -- $new_files
trap '[ -n "$new_files" ] && git -C "$tree" reset -q -- $new_files' EXIT

git diff --no-color --no-ext-diff -- python/sglang ":(exclude)$fa4_hook" > "$out"

if grep -q "$fa4_hook" "$out"; then
    echo "error: FA4 hook leaked into $out" >&2
    exit 1
fi

echo "files:"
grep '^diff --git ' "$out" | awk '{print "  " $3}' | sed 's|^  a/|  |'
python3 -I "$root/serving/check_patch.py" "$out" --tree "$tree"
echo "bytes: $(wc -c < "$out" | tr -d ' ')"
echo "md5:   $(md5 -q "$out" 2>/dev/null || md5sum "$out" | cut -d' ' -f1)"
