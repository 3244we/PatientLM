"""
prepare_data.py

Convert PatientLM JSONL and HealthChat JSONL into a VeRL SFT parquet.

Parquet schema:
  - id:            str
  - system_prompt: str
  - turns_json:    str  (JSON-encoded list of turn dicts)

Split:
  - write train.parquet and val.parquet only

Turn dict:
  {
    "user_text":         str,         # source user text
    "assistant_text":    str | null,  # source assistant text; null on the terminal turn
    "action":            "pop" | "keep" | "terminate",
    "controller_action": "pop" | "keep" | "terminate",  # alias of action
    "node_content":      str | null,  # disclosure item released on pop
    "stack_before":      list[str],   # pending disclosure items before this action
    "controller_prompt": str,         # set only on the turn a disclosure item first becomes current
    "taxonomy_types":    list[str],   # e.g. ["B"] or ["C", "D"]
    "trainable":         bool,        # False means context only
  }

Prefix keep turns before the first pop are context only (trainable=False).
Later keep turns remain supervised.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def load_healthchat(path: str) -> dict[str, dict]:
    """Load HealthChat as id -> conversations and taxonomy labels."""
    hc = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            healthchat_meta = d.get("healthchat_meta", {})
            hc[d["id"]] = {
                "conversations": d["conversations"],
                "taxonomy_messages_classified": healthchat_meta.get(
                    "taxonomy_messages_classified", []
                ),
            }
    return hc


def load_patientlm(path: str) -> list[dict]:
    """Load PatientLM JSONL records."""
    samples = []
    with open(path) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def extract_user_assistant_turns(
    conversations: list[dict], num_user_turns: int
) -> tuple[list[str], list[str]]:
    """
    Extract the first num_user_turns (user, assistant) pairs.

    Conversations use {"from": "human"|"gpt", "value": "..."}.
    Returns user texts and assistant texts of that length. A missing
    assistant reply is an empty string.
    """
    user_texts = []
    assistant_texts = []

    human_count = 0
    for i, msg in enumerate(conversations):
        if msg["from"] == "human":
            human_count += 1
            if human_count > num_user_turns:
                break
            user_texts.append(msg["value"])
            # following assistant reply, if present
            if i + 1 < len(conversations) and conversations[i + 1]["from"] == "gpt":
                assistant_texts.append(conversations[i + 1]["value"])
            else:
                assistant_texts.append("")

    return user_texts, assistant_texts


def count_user_turns(conversations: list[dict]) -> int:
    """Count user turns in the source conversation."""
    return sum(1 for msg in conversations if msg["from"] == "human")


def get_code_category(code: str) -> str | None:
    if not code:
        return None
    cat = code[0].upper()
    return cat if cat in {"A", "B", "C", "D"} else None


def get_turn_taxonomy_types(taxonomy_codes: list[str]) -> list[str]:
    cats = sorted(
        {
            cat
            for code in taxonomy_codes
            if (cat := get_code_category(code)) is not None
        }
    )
    return cats


def is_turn_trainable(user_turn_idx: int, taxonomy_types: list[str]) -> bool:
    cat_set = set(taxonomy_types)
    if cat_set == {"D"}:
        return False
    if user_turn_idx == 0 and cat_set in ({"C"}, {"C", "D"}):
        return False
    return True


def build_turns(
    user_texts: list[str],
    assistant_texts: list[str],
    nodes: list[dict],
    node_controller_prompts: list[str],
    taxonomy_per_user_turn: list[list[str]],
    append_terminate: bool,
) -> list[dict]:
    """
    Build the training turn list.

    nodes: PatientLM disclosure items, including an optional end field.
    append_terminate: True only when the source conversation ends naturally.
        Truncated samples do not receive a terminate turn.
    """
    # Map turn number to node, excluding empty terminal placeholders.
    turn_to_node: dict[int, dict] = {}
    for node in nodes:
        if not node.get("end", False):
            turn_to_node[node["turn"]] = node
        else:
            # A node marked end is still valid when it has content.
            if node.get("semantic_content", "").strip():
                turn_to_node[node["turn"]] = node

    # Disclosure items in turn order, used as the stack.
    valid_nodes = sorted(
        [n for n in nodes if n.get("semantic_content", "").strip()],
        key=lambda n: n["turn"],
    )
    # Initial stack: semantic content of every disclosure item.
    full_stack = [n["semantic_content"] for n in valid_nodes]

    turns = []
    stack_ptr = 0       # index of the next disclosure item to pop
    last_ctx_ptr = -1   # last stack_ptr that already received a controller prompt

    def _node_ctx_for(ptr: int) -> str:
        """Return the controller prompt only on the turn an item first becomes current."""
        nonlocal last_ctx_ptr
        if ptr == last_ctx_ptr:
            return ""
        last_ctx_ptr = ptr
        if ptr < len(node_controller_prompts):
            return node_controller_prompts[ptr] or ""
        return ""

    for k, (user_text, assistant_text) in enumerate(
        zip(user_texts, assistant_texts), start=1
    ):
        current_stack = full_stack[stack_ptr:]
        taxonomy_codes = (
            taxonomy_per_user_turn[k - 1]
            if k - 1 < len(taxonomy_per_user_turn)
            else []
        )
        taxonomy_types = get_turn_taxonomy_types(taxonomy_codes)
        trainable = is_turn_trainable(k - 1, taxonomy_types)
        # Attach the controller prompt once, on the turn the item first becomes current.
        controller_prompt = _node_ctx_for(stack_ptr)

        if k in turn_to_node:
            node_content = full_stack[stack_ptr]
            stack_ptr += 1
            turn = {
                "user_text": user_text,
                "assistant_text": assistant_text if assistant_text else None,
                "action": "pop",
                "controller_action": "pop",
                "node_content": node_content,
                "stack_before": current_stack,
                "controller_prompt": controller_prompt,
                "taxonomy_types": taxonomy_types,
                "trainable": trainable,
            }
        else:
            # Prefix keep turns, before any pop, are context only.
            keep_trainable = bool(trainable and stack_ptr > 0)
            turn = {
                "user_text": user_text,
                "assistant_text": assistant_text if assistant_text else None,
                "action": "keep",
                "controller_action": "keep",
                "node_content": None,
                "stack_before": current_stack,
                "controller_prompt": controller_prompt,
                "taxonomy_types": taxonomy_types,
                "trainable": keep_trainable,
            }

        turns.append(turn)

    if append_terminate:
        terminate_stack = full_stack[stack_ptr:]  # empty when every item was released
        turns.append(
            {
                "user_text": "",
                "assistant_text": None,
                "action": "terminate",
                "controller_action": "terminate",
                "node_content": None,
                "stack_before": terminate_stack,
                "controller_prompt": "",
                "taxonomy_types": [],
                "trainable": True,
            }
        )

    return turns


def process_sample(sample: dict, healthchat: dict[str, list[dict]]) -> dict | None:
    """Convert one PatientLM sample. Return None when the source id is missing."""
    sid = sample["id"]
    if sid not in healthchat:
        return None

    healthchat_row = healthchat[sid]
    conversations = healthchat_row["conversations"]
    taxonomy = healthchat_row.get("taxonomy_messages_classified", [])
    num_user_turns = sample["num_user_turns"]
    nodes = sample["nodes"]
    full_user_turns = count_user_turns(conversations)

    user_texts, assistant_texts = extract_user_assistant_turns(conversations, num_user_turns)

    if len(user_texts) < num_user_turns:
        # Skip when the source conversation is shorter than the annotation.
        return None

    # If the source conversation continues, this sample was truncated.
    # Do not train that cutoff as a terminate action.
    append_terminate = full_user_turns == num_user_turns
    taxonomy_per_user_turn = [
        entry.get("taxonomy_codes", []) for entry in taxonomy[::2]
    ]
    # Controller prompts aligned with nodes and stack_ptr.
    # Accept node["controller_prompt"] or sample["node_controller_prompts"].
    valid_nodes_sorted = sorted(
        [n for n in nodes if n.get("semantic_content", "").strip()],
        key=lambda n: n["turn"],
    )
    node_controller_prompts = [
        (n.get("controller_prompt") or "") for n in valid_nodes_sorted
    ]
    if not any(node_controller_prompts):
        fallback = sample.get("node_controller_prompts")
        if isinstance(fallback, list):
            node_controller_prompts = [str(x or "") for x in fallback]
    turns = build_turns(
        user_texts,
        assistant_texts,
        nodes,
        node_controller_prompts=node_controller_prompts,
        taxonomy_per_user_turn=taxonomy_per_user_turn,
        append_terminate=append_terminate,
    )

    return {
        "id": sid,
        "system_prompt": sample["system_prompt"],
        "has_natural_ending": append_terminate,
        "turns_json": json.dumps(turns, ensure_ascii=False),
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare PatientLM SFT parquet data")
    parser.add_argument(
        "--patientlm",
        default="./generated_data/healthchat_patientlm_filtered_node_ctrl/patientlm_dataset_with_controller_prompt.jsonl",
    )
    parser.add_argument(
        "--healthchat",
        default="./raw_data/HealthChat-11K_sharegpt/HealthChat-11K_sharegpt.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="./data/training/patientlm",
    )
    parser.add_argument("--val_ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_ids",
        default=None,
        help="JSON file with 'train' and 'val' id lists (data/healthchat/splits.json). "
        "When given, rows are assigned to the released splits in the released order "
        "instead of a random split.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading HealthChat...")
    healthchat = load_healthchat(args.healthchat)
    print(f"  Loaded {len(healthchat)} conversations")

    print("Loading PatientLM...")
    samples = load_patientlm(args.patientlm)
    print(f"  Loaded {len(samples)} samples")

    rows = []
    skipped = 0
    for sample in tqdm(samples, desc="Processing"):
        row = process_sample(sample, healthchat)
        if row is None:
            skipped += 1
            continue
        rows.append(row)

    print(f"Processed: {len(rows)} rows, skipped: {skipped}")

    # Print one example.
    if rows:
        ex = rows[0]
        turns = json.loads(ex["turns_json"])
        print("\n=== Sample ===")
        print(f"ID: {ex['id']}")
        print(f"System prompt (first 100): {ex['system_prompt'][:100]}")
        print(f"Num turns: {len(turns)}")
        print(f"Has natural ending: {ex.get('has_natural_ending')}")
        for i, t in enumerate(turns[:3]):
            print(f"  Turn {i+1}: action={t['action']}, stack_size={len(t['stack_before'])}")
            if t['node_content']:
                print(f"    node: {t['node_content'][:60]}")
            print(f"    user: {t['user_text'][:60]}")

    # Train/validation split.
    if args.split_ids:
        with open(args.split_ids, encoding="utf-8") as f:
            split_ids = json.load(f)
        by_id = {row["id"]: row for row in rows}
        missing = {name: [i for i in split_ids[name] if i not in by_id] for name in ("train", "val")}
        for name, ids in missing.items():
            if ids:
                print(f"  WARNING: {len(ids)} {name} ids have no processed row (first: {ids[0]})")
        train_rows = [by_id[i] for i in split_ids["train"] if i in by_id]
        val_rows = [by_id[i] for i in split_ids["val"] if i in by_id]
    else:
        random.seed(args.seed)
        random.shuffle(rows)
        n_val = max(1, int(len(rows) * args.val_ratio))
        val_rows = rows[:n_val]
        train_rows = rows[n_val:]

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)

    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    print(f"\nSaved:")
    print(f"  train: {train_path}  ({len(train_rows)} rows)")
    print(f"  val:   {val_path}   ({len(val_rows)} rows)")


if __name__ == "__main__":
    main()
