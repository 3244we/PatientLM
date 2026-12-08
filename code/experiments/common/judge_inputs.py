"""Shared inputs of the judge-robustness and self-preference analyses (Qwen3.6-27B vs Muse-Glimmer-30B judges).

DCS judgments: one directory per judge with ``<subdir>/final_success.jsonl`` per simulator (written by
code/evaluation/scripts/judge_final_dialogue_success.py for Qwen, judge_robustness/run_muse_rejudge.sh dcs for
Muse). IA judgments: jsonl files with one row per (model_kind, id) and a ``label`` (adherent / non_adherent), written
by code/evaluation/scripts/judge_intent_adherence_qwen.py for Qwen and judge_robustness/run_muse_rejudge.sh ia for
Muse. Subdirectories and model_kind values default to the names below and can be overridden on the command line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# label, model family (as in the self-preference table), DCS subdirectory, IA model_kind
SIMULATORS = [
    ('PatientLM', 'Qwen3.5-9B (trained)', 'patientlm', 'patientlm_qwen35_246'),
    ('UserLM-9B', 'Qwen3.5-9B (trained)', 'userlm_9b', 'userlm_qwen35_246'),
    ('Qwen3.6-27B', 'Qwen3.6-27B (= judge)', 'qwen36_27b', 'qwen36_27b'),
    ('GPT-5.4', 'non-Qwen', 'gpt54', 'openai_gpt54_user'),
    ('UserLM-8B', 'Llama3-8B (non-Qwen)', 'userlm_8b', 'old_userlm_8b'),
    ('PatientSimulator', 'Qwen2.5-72B + LoRA', 'patient_simulator', 'zhaocheng_patient_simulator'),
]
QWEN_FAMILY = ['Qwen3.6-27B', 'PatientLM', 'UserLM-9B', 'PatientSimulator']
REFERENCES = ['GPT-5.4', 'UserLM-8B']


def add_args(p: argparse.ArgumentParser, dcs: bool = True, ia: bool = True) -> None:
    if dcs:
        p.add_argument('--qwen-dcs-root', required=True, help='directory with <subdir>/final_success.jsonl (Qwen judge)')
        p.add_argument('--muse-dcs-root', required=True, help='directory with <subdir>/final_success.jsonl (Muse judge)')
        p.add_argument('--dcs-subdir', action='append', default=[], metavar='LABEL=SUBDIR',
                       help='override the DCS subdirectory of a simulator (default: ' +
                            ', '.join(f'{s[0]}={s[2]}' for s in SIMULATORS) + ')')
    if ia:
        p.add_argument('--qwen-ia', action='append', required=True, metavar='JSONL', help='Qwen IA judgments (repeat)')
        p.add_argument('--muse-ia', action='append', required=True, metavar='JSONL', help='Muse IA judgments (repeat)')
        p.add_argument('--ia-kind', action='append', default=[], metavar='LABEL=MODEL_KIND',
                       help='override the IA model_kind of a simulator (default: ' +
                            ', '.join(f'{s[0]}={s[3]}' for s in SIMULATORS) + ')')


def _overrides(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        k, v = pair.split('=', 1)
        out[k] = v
    return out


def dcs_paths(args) -> dict[str, tuple[Path, Path]]:
    """label -> (Qwen final_success.jsonl, Muse final_success.jsonl)."""
    sub = {s[0]: s[2] for s in SIMULATORS} | _overrides(args.dcs_subdir)
    return {label: (Path(args.qwen_dcs_root) / sub[label] / 'final_success.jsonl',
                    Path(args.muse_dcs_root) / sub[label] / 'final_success.jsonl') for label, *_ in SIMULATORS}


def ia_kinds(args) -> dict[str, str]:
    """label -> IA model_kind."""
    return {s[0]: s[3] for s in SIMULATORS} | _overrides(args.ia_kind)


def load_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def load_item_scores(path) -> dict[tuple, float]:
    """(dialogue id, node_index) -> item score."""
    D = {}
    for r in load_jsonl(path):
        for n in r['node_judgments']:
            D[(r['id'], n['node_index'])] = float(n['score'])
    return D


def load_ia_rows(paths) -> list[dict]:
    rows = []
    for p in paths:
        rows += load_jsonl(p)
    return rows


def adherent_map(rows) -> dict[tuple, bool]:
    """(model_kind, id) -> judged adherent."""
    return {(r['model_kind'], r['id']): r['label'] == 'adherent' for r in rows}
