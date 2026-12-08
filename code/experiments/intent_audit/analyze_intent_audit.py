#!/usr/bin/env python3
"""Human audit of structured-intent construction (100 cases: 50 HealthBench, 50 HealthChat).

Reads the two annotation tables (annotation_turns.csv, annotation_cases.csv; format in README.md)
and reports the rows of the appendix table "Human audit of structured-intent construction on 100 cases":

1. Turn-function agreement between the LLM labels and the human labels (HealthBench turns only):
   Cohen's kappa over the five types (A / B / AB / C / D) and over the three controller actions
   (A, B, AB -> pop; C -> keep; D -> excluded from the plan). CIs: 2,000 bootstrap resamples of cases.
2. Omissions and hallucinations of the disclosure items. The omission denominator is every
   HealthBench user turn (their turn functions come from our LLM labeler, so omissions caused by a
   C/D label count) plus every HealthChat user turn that has a disclosure item (HealthChat turns
   without an item follow the dataset's own labels; the generator was not called for them).
   Hallucinations are counted over turns that have a disclosure item.
3. Profiles: early leak (0 none / 1 scenario-level / 2 detailed) and fit (2 fits / 1 minor issues /
   0 wrong role or goal), per case.

  python code/experiments/intent_audit/analyze_intent_audit.py ANNOTATION_DIR \
      --output results/intent_audit/report.md
"""
import argparse
import collections as C
import csv
import random
from pathlib import Path


def norm(x):
    x = x.strip().upper().replace('+', '').replace(' ', '')
    return ''.join(sorted(set(x)))  # 'A+B' -> 'AB'


def kappa(a, b):
    n = len(a)
    labs = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = C.Counter(a), C.Counter(b)
    pe = sum(ca[lab] * cb[lab] for lab in labs) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float('nan'), po


def pct(n, m):
    return f"{n}/{m} ({100 * n / m:.1f}%)"


def to_act(x):
    return 'pop' if ('A' in x or 'B' in x) else ('keep' if x == 'C' else 'none')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('annotation_dir', help='directory with annotation_turns.csv and annotation_cases.csv')
    ap.add_argument('--output', default='results/intent_audit/report.md')
    args = ap.parse_args()

    d = Path(args.annotation_dir)
    T = list(csv.DictReader(open(d / 'annotation_turns.csv', encoding='utf-8-sig')))
    K = list(csv.DictReader(open(d / 'annotation_cases.csv', encoding='utf-8-sig')))
    rng = random.Random(20261110)

    def boot(fn, items, B=2000):
        vals = []
        for _ in range(B):
            s = [items[rng.randrange(len(items))] for _ in items]
            try:
                vals.append(fn(s))
            except ZeroDivisionError:
                pass
        vals.sort()
        return vals[int(.025 * len(vals))], vals[int(.975 * len(vals)) - 1]

    lines = ["# Human audit of structured-intent construction", "",
             f"Turn-level rows: {len(T)}; case-level rows: {len(K)}. CIs: 2,000 bootstrap resamples of cases.", ""]

    # 1. Turn functions (HealthBench only): LLM labels vs human labels.
    hb = [r for r in T if r['dataset'] == 'healthbench']
    hc = [r for r in T if r['dataset'] == 'healthchat']
    pairs = [(norm(r['model_types']), norm(r['human_types']), r['case_id']) for r in hb
             if r['human_types'].strip() not in ('', 'N/A') and r['model_types'].strip()]
    k5, po5 = kappa([p[0] for p in pairs], [p[1] for p in pairs])
    k3, po3 = kappa([to_act(p[0]) for p in pairs], [to_act(p[1]) for p in pairs])
    cases = sorted({p[2] for p in pairs})
    bycase = C.defaultdict(list)
    for p in pairs:
        bycase[p[2]].append(p)

    def k_from(cs, f=lambda x: x):
        ps = [p for c in cs for p in bycase[c]]
        return kappa([f(p[0]) for p in ps], [f(p[1]) for p in ps])[0]

    ci5 = boot(lambda cs: k_from(cs), cases)
    ci3 = boot(lambda cs: k_from(cs, to_act), cases)
    conf = C.Counter((p[0], p[1]) for p in pairs)
    lines += ["## 1. Turn functions (HealthBench, LLM labels vs human labels)", "",
              f"- Valid turns: {len(pairs)} ({len(cases)} cases)",
              f"- Five types (A / B / AB / C / D): agreement {po5:.3f}, Cohen's kappa = {k5:.3f} [{ci5[0]:.3f}, {ci5[1]:.3f}]",
              f"- Controller actions (A/B/AB -> pop, C -> keep, D -> excluded): agreement {po3:.3f}, "
              f"kappa = {k3:.3f} [{ci3[0]:.3f}, {ci3[1]:.3f}]",
              "", "Confusion (rows = LLM, columns = human):", ""]
    labs = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    lines += ["| LLM \\ human | " + " | ".join(labs) + " |", "|---" * (len(labs) + 1) + "|"]
    for a in labs:
        lines.append(f"| {a} | " + " | ".join(str(conf[(a, b)]) for b in labs) + " |")
    lines.append("")

    # 2. Disclosure items: omissions and hallucinations.
    has_node = lambda r: bool(r['node_content'].strip())  # noqa: E731
    omission_rows = hb + [r for r in hc if has_node(r)]
    m = [int(r['missed_level']) for r in omission_rows]
    hn = [int(r['halluc_level']) for r in T if has_node(r)]
    lines += ["## 2. Disclosure items", "",
              f"- User turns with any / severe omission: {pct(sum(x >= 1 for x in m), len(m))} / "
              f"{pct(sum(x == 2 for x in m), len(m))}",
              f"  (all {len(hb)} HealthBench turns + {sum(has_node(r) for r in hc)} HealthChat turns with an item; "
              f"{sum(not has_node(r) for r in hc)} HealthChat turns without an item are excluded, "
              f"{sum(int(r['missed_level']) >= 1 for r in hc if not has_node(r))} of them with lost content)",
              f"- Disclosure items with any / severe hallucination: {pct(sum(x >= 1 for x in hn), len(hn))} / "
              f"{pct(sum(x == 2 for x in hn), len(hn))}",
              "", "Per dataset (omissions over all user turns):", "",
              "| Dataset | Turns | Severe omission (2) | Any omission (>=1) | Turns with item | Severe hallucination (2) | Any hallucination (>=1) |",
              "|---|---|---|---|---|---|---|"]
    for name, rows in [('HealthBench', hb), ('HealthChat', hc), ('Total', T)]:
        mm = [int(r['missed_level']) for r in rows]
        hh = [int(r['halluc_level']) for r in rows if has_node(r)]
        lines.append(f"| {name} | {len(rows)} | {pct(sum(x == 2 for x in mm), len(mm))} | {pct(sum(x >= 1 for x in mm), len(mm))} | "
                     f"{len(hh)} | {pct(sum(x == 2 for x in hh), len(hh))} | {pct(sum(x >= 1 for x in hh), len(hh))} |")
    lines.append("")

    # 3. Profiles.
    lines += ["## 3. Profiles", "", "| Dataset | Cases | Early leak 0 / 1 / 2 | Profile fit 2 / 1 / 0 |", "|---|---|---|---|"]
    for name, ds in [('HealthBench', 'healthbench'), ('HealthChat', 'healthchat'), ('Total', None)]:
        rows = [r for r in K if ds is None or r['dataset'] == ds]
        el = C.Counter(r['early_leak'] for r in rows)
        pf = C.Counter(r['profile_fit'] for r in rows)
        lines.append(f"| {name} | {len(rows)} | {el['0']} / {el['1']} / {el['2']} | {pf['2']} / {pf['1']} / {pf['0']} |")
    lines.append("")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding='utf-8')
    print("\n".join(lines))


if __name__ == '__main__':
    main()
