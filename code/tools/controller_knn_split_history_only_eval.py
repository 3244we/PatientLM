#!/usr/bin/env python3
"""History-only train/val kNN classifier for PatientLM controller decisions.

Embeds only the visible conversation history before the current patient turn.
No profile, semantic node, node controller context, taxonomy, or runtime state is
included in the embedding text.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_CONTROLLER_OUTPUT = (
    Path(__file__).resolve().parents[2] / "code" / "data_generation" / "output"
)

from controller_knn_entropy import (
    ACTIONS,
    ACTION_TO_ID,
    classification_metrics,
    entropy_from_counts,
    extract_section,
    iter_jsonl,
    load_official_result_rows,
    pop_binary_metrics,
    record_key,
    best_binary_f1,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-glob', default=str(_CONTROLLER_OUTPUT / 'eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*' / 'raw_responses.jsonl'))
    p.add_argument('--results-glob', default=str(_CONTROLLER_OUTPUT / 'eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*' / 'results.jsonl'))
    p.add_argument('--train-ids', default=str(_CONTROLLER_OUTPUT / 'controller_knn_entropy_allminilm_k20_20260707' / 'train_ids.txt'))
    p.add_argument('--val-ids', default=str(_CONTROLLER_OUTPUT / 'controller_knn_entropy_allminilm_k20_20260707' / 'val_ids.txt'))
    p.add_argument('--out-dir', default=str(_CONTROLLER_OUTPUT / 'controller_knn_split_history_only_allminilm_k20_20260707'))
    p.add_argument('--model', default='all-MiniLM-L6-v2')
    p.add_argument('--k', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-chars', type=int, default=6000)
    p.add_argument('--include-invalid-json', action='store_true', default=True)
    return p.parse_args()


def read_ids(path):
    return set(x.strip() for x in open(path, encoding='utf-8') if x.strip())


def fmt(x):
    return f'{x:.4f}'


def write_csv(path, rows, fields):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def history_only_text(raw_row, max_chars):
    prompt = raw_row.get('user_prompt') or ''
    hist = extract_section(
        prompt,
        'Conversation History before this patient turn:',
        ['\n\nDecision policy:', '\n\nAvailable Actions:'],
    )
    hist = ' '.join((hist or 'No conversation history.').split())
    if max_chars > 0 and len(hist) > max_chars:
        hist = hist[-max_chars:]
    return hist


def load_history_records(raw_paths, official_rows, max_chars):
    needed = Counter(record_key(r) for r in official_rows)
    buckets = defaultdict(list)
    for raw in iter_jsonl(raw_paths):
        key = record_key(raw)
        if needed[key] <= 0:
            continue
        if len(buckets[key]) >= needed[key]:
            continue
        text = history_only_text(raw, max_chars=max_chars)
        buckets[key].append({
            'text': text,
            'source_file': raw.get('_source_file', ''),
            'source_line': raw.get('_source_line', ''),
        })
    used = Counter(); records = []; unmatched = 0
    for row in official_rows:
        key = record_key(row)
        idx = used[key]
        bucket = buckets.get(key, [])
        if idx < len(bucket):
            info = bucket[idx]; used[key] += 1
            text = info['text']; source_file = info['source_file']; source_line = info['source_line']
        else:
            unmatched += 1
            text = 'No conversation history.'
            source_file = row.get('_source_file', ''); source_line = row.get('_source_line', '')
        records.append({
            'id': row.get('id', ''),
            'source_file': source_file,
            'source_line': source_line,
            'turn': row.get('turn', ''),
            'specialty': row.get('specialty', ''),
            'node_type': row.get('node_type', ''),
            'is_terminal_step': bool(row.get('is_terminal_step')),
            'gold_action': row.get('gold_action'),
            'pred_action': row.get('pred_action'),
            'valid_json': bool(row.get('valid_json', True)),
            'taxonomy_categories': ';'.join(row.get('turn_taxonomy_categories') or []),
            'taxonomy_codes': ';'.join(row.get('turn_taxonomy_codes') or []),
            'node_content': row.get('node_content', ''),
            'text': text,
        })
    return records, unmatched


def main():
    args = parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    raw_paths = sorted(glob.glob(args.raw_glob))
    result_paths = sorted(glob.glob(args.results_glob))
    official_rows, skipped = load_official_result_rows(result_paths, include_invalid_json=args.include_invalid_json)
    records, unmatched = load_history_records(raw_paths, official_rows, max_chars=args.max_chars)
    train_ids = read_ids(args.train_ids); val_ids = read_ids(args.val_ids)
    train = [r for r in records if str(r['id']) in train_ids]
    val = [r for r in records if str(r['id']) in val_ids]
    other = [r for r in records if str(r['id']) not in train_ids and str(r['id']) not in val_ids]
    print(json.dumps({'records': len(records), 'train_decisions': len(train), 'val_decisions': len(val), 'other_decisions': len(other), 'unmatched': unmatched, 'skipped_results': skipped}, indent=2))

    model = SentenceTransformer(args.model, device=args.device)
    train_emb = model.encode([r['text'] for r in train], batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype('float32')
    val_emb = model.encode([r['text'] for r in val], batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype('float32')

    index = faiss.IndexFlatIP(train_emb.shape[1])
    index.add(train_emb)
    sims, nbrs = index.search(val_emb, args.k)

    train_gold = [r['gold_action'] for r in train]
    train_gold_ids = np.array([ACTION_TO_ID[g] for g in train_gold], dtype=np.int64)
    val_gold = [r['gold_action'] for r in val]
    val_controller = [r['pred_action'] for r in val]
    val_gold_ids = np.array([ACTION_TO_ID[g] for g in val_gold], dtype=np.int64)

    knn_pred = []; rows = []; prob = []; entropy = []
    for i, r in enumerate(val):
        ids = train_gold_ids[nbrs[i]]
        counts = [int(np.sum(ids == j)) for j in range(len(ACTIONS))]
        pred = ACTIONS[int(np.argmax(np.asarray(counts)))]
        knn_pred.append(pred)
        ent, ent_norm = entropy_from_counts(counts)
        probs = [c / args.k for c in counts]
        prob.append(probs); entropy.append(ent_norm)
        rows.append({
            'id': r['id'], 'turn': r['turn'], 'specialty': r['specialty'], 'node_type': r['node_type'],
            'is_terminal_step': r['is_terminal_step'], 'gold_action': r['gold_action'],
            'controller_pred': r['pred_action'], 'knn_pred': pred,
            'controller_correct': int(r['pred_action'] == r['gold_action']), 'knn_correct': int(pred == r['gold_action']),
            'knn_entropy_norm': ent_norm, 'neighbor_keep': counts[0], 'neighbor_pop': counts[1], 'neighbor_terminate': counts[2],
            'p_keep': probs[0], 'p_pop': probs[1], 'p_terminate': probs[2],
            'mean_neighbor_sim': float(np.mean(sims[i])), 'history_text': r['text'],
        })

    prob_np = np.array(prob, dtype=np.float64)
    entropy_np = np.array(entropy, dtype=np.float64)
    error_np = np.array([0 if p == g else 1 for p, g in zip(knn_pred, val_gold)], dtype=np.float64)
    controller_metrics = classification_metrics(val_gold, val_controller)
    knn_metrics = classification_metrics(val_gold, knn_pred)
    controller_pop = pop_binary_metrics(val_gold, val_controller)
    knn_pop = pop_binary_metrics(val_gold, knn_pred)
    keep_upper = best_binary_f1(prob_np[:, ACTION_TO_ID['keep']], val_gold_ids == ACTION_TO_ID['keep'])
    try:
        from scipy.stats import spearmanr
        sp = spearmanr(entropy_np, error_np)
        spearman = float(sp.correlation); spearman_p = float(sp.pvalue)
    except Exception:
        spearman = None; spearman_p = None

    summary = {
        'config': vars(args),
        'n_records_all': len(records),
        'train_decisions': len(train),
        'val_decisions': len(val),
        'other_decisions': len(other),
        'train_label_counts': dict(Counter(train_gold)),
        'val_label_counts': dict(Counter(val_gold)),
        'controller_val_metrics': controller_metrics,
        'history_only_knn_val_metrics': knn_metrics,
        'controller_val_pop_binary': controller_pop,
        'history_only_knn_val_pop_binary': knn_pop,
        'val_entropy': {
            'mean': float(entropy_np.mean()), 'median': float(np.median(entropy_np)),
            'p75': float(np.quantile(entropy_np, .75)), 'p90': float(np.quantile(entropy_np, .90)),
        },
        'history_only_knn_keep_upper_by_thresholding_p_keep_on_val': keep_upper,
        'entropy_error_association_for_history_only_knn': {
            'pearson_corr': float(np.corrcoef(entropy_np, error_np)[0, 1]),
            'spearman_corr': spearman, 'spearman_pvalue': spearman_p,
        },
    }
    json.dump(summary, open(out / 'summary.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    write_csv(out / 'val_per_sample_history_only_knn_split.csv', rows, ['id','turn','specialty','node_type','is_terminal_step','gold_action','controller_pred','knn_pred','controller_correct','knn_correct','knn_entropy_norm','neighbor_keep','neighbor_pop','neighbor_terminate','p_keep','p_pop','p_terminate','mean_neighbor_sim','history_text'])

    md = []
    md.append('# Controller History-Only kNN Train-Val Split Evaluation\n')
    md.append(f'- Train decisions: {len(train)}')
    md.append(f'- Val decisions: {len(val)}')
    md.append(f'- Model: `{args.model}`')
    md.append(f'- k: {args.k}')
    md.append('- Embedding input: conversation history only')
    md.append('\n## Three-Class Metrics on Val\n')
    md.append('| method | accuracy | macro F1 | keep P | keep R | keep F1 | pop F1 | terminate F1 |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, m in [('controller', controller_metrics), ('history-only train-val kNN majority', knn_metrics)]:
        md.append(f"| {name} | {fmt(m['accuracy'])} | {fmt(m['macro_f1'])} | {fmt(m['keep_precision'])} | {fmt(m['keep_recall'])} | {fmt(m['keep_f1'])} | {fmt(m['pop_f1'])} | {fmt(m['terminate_f1'])} |")
    md.append('\n## Pop Binary on Val\n')
    md.append('| method | accuracy | F1 | balanced accuracy |')
    md.append('|---|---:|---:|---:|')
    for name, m in [('controller', controller_pop), ('history-only train-val kNN majority', knn_pop)]:
        md.append(f"| {name} | {fmt(m['accuracy'])} | {fmt(m['f1'])} | {fmt(m['balanced_accuracy'])} |")
    md.append('\n## History-Only kNN p_keep Oracle on Val\n')
    md.append('| metric | value |')
    md.append('|---|---:|')
    for k in ['f1','precision','recall','threshold','predicted_positive']:
        v = keep_upper[k]
        md.append(f"| {k} | {fmt(v) if isinstance(v, float) else v} |")
    (out / 'report.md').write_text('\n'.join(md), encoding='utf-8')

    print(json.dumps({
        'out_dir': str(out), 'train_decisions': len(train), 'val_decisions': len(val),
        'controller_val_keep_f1': controller_metrics['keep_f1'],
        'history_only_knn_val_keep_f1': knn_metrics['keep_f1'],
        'controller_val_macro_f1': controller_metrics['macro_f1'],
        'history_only_knn_val_macro_f1': knn_metrics['macro_f1'],
        'history_only_knn_keep_threshold_oracle_f1': keep_upper['f1'],
    }, indent=2))


if __name__ == '__main__':
    main()
