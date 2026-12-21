"""Opt-in adapter for strictly formatted records. Never infer that an unparsed key is missing."""

import re
from collections import defaultdict

class Records:
    """Opt-in exact route for `KEY <name> = <value>` lines, asked as `GET <name>`. Missing means no matching record
    in that schema (never that the fact is absent from free text); contradictory values give `conflict`."""

    def __init__(self, schema="kv"):
        if schema != "kv":
            raise ValueError("the only record schema is kv")
        self.schema = schema
        self.values = defaultdict(set)

    def append(self, text):
        for line in text.splitlines():
            m = re.fullmatch(r"KEY\s+(\S+)\s*=\s*(.+)", line.strip())
            if m and m[2].strip():
                self.values[m[1]].add(m[2].strip())

    def ask(self, q):
        m = re.fullmatch(r"GET\s+(\S+)", q.strip())
        if not m:
            return "fallback", None
        vs = self.values.get(m[1], set())
        if not vs:
            return "no_matching_record", None
        if len(vs) > 1:
            return "conflict", None
        return "found", next(iter(vs))
