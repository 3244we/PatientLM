#!/usr/bin/env python3
"""Merge sharded profile files into one file with exactly one row per HealthBench case (in prompt order).

Usage: python merge_profiles.py OUT 'GLOB' [--prompts PROMPTS]. Exits 1 if any case is missing.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[3] / 'data' / 'evaluation' / 'healthbench_sample.with_base_controller_prompt.jsonl'

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('out')
ap.add_argument('pattern', help='glob of the shard files')
ap.add_argument('--prompts', default=str(PROMPTS))
args = ap.parse_args()
by = {}
for f in sorted(glob.glob(args.pattern)):
    if f == args.out:
        continue
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            by.setdefault(r['id'], r)
ids = [json.loads(l)['id'] for l in open(args.prompts) if l.strip()]
missing = [i for i in ids if i not in by]
with open(args.out, 'w') as g:
    for i in ids:
        if i in by:
            g.write(json.dumps(by[i], ensure_ascii=False) + '\n')
print(f'merged {len(ids) - len(missing)}/{len(ids)} -> {args.out}; missing {len(missing)}')
sys.exit(1 if missing else 0)
