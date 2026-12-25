#!/bin/bash
# Alternate stock and fork llama-bench and print medians.
# usage: W=work engine/qwen35/scripts/ab.sh model.gguf [rounds]      (build.sh with STOCK=1 first)
set -euo pipefail
W=$(cd "${W:?set W=<work dir>}" && pwd); m=$1; rounds=${2:-5}; tmp=$(mktemp)
for r in $(seq "$rounds"); do
  for who in stock fork; do
    B=$W/llama.cpp/build/bin/llama-bench; [ $who = fork ] && B=$W/llama.cpp-engram/build/bin/llama-bench
    "$B" -m "$m" -p 512 -n 48 -r 1 2>/dev/null | grep -E 'pp512|tg48' |
      awk -F'|' -v w=$who '{t=$(NF-2); v=$(NF-1); gsub(/ /,"",t); split(v,a," "); print w, t, a[1]}' >> "$tmp"
  done
done
python3 -I - "$tmp" <<'PY'
import sys, statistics as st, collections
d = collections.defaultdict(list)
for line in open(sys.argv[1]):
    w, t, v = line.split(); d[(t, w)].append(float(v))
for t in ('pp512', 'tg48'):
    a, b = d[(t, 'stock')], d[(t, 'fork')]
    print(f"{t}: stock {st.median(a):.2f}  fork {st.median(b):.2f}  x{st.median(b)/st.median(a):.2f}"
          f"   (stock {min(a):.1f}-{max(a):.1f}, fork {min(b):.1f}-{max(b):.1f})")
PY
rm "$tmp"
