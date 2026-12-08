#!/usr/bin/env python3
"""
Filter HealthChat-11K.

Rules:
1. Use the released HealthChat-11K file.
2. Drop conversations whose specialty is not medical
   (specialty_conversation_classification == 22, or outside 1-21).
3. Drop conversations with no taxonomy labels.
4. max_seq_len = 1536. The final assistant message is not counted.
   Over-long conversations are cut on a turn boundary.
5. Individual user turns are not length-limited.
"""

import json
from pathlib import Path

from transformers import AutoTokenizer


def count_total_tokens(conversation, tokenizer):
    """Token count used for the length limit.

    If the last message is an assistant turn, it is excluded.
    """
    msgs = conversation.get("conversations") or []
    if not msgs:
        return 0
    end = len(msgs)
    if msgs[-1].get("from") == "gpt":
        end -= 1
    if end <= 0:
        return 0
    full_text = ""
    for msg in msgs[:end]:
        full_text += msg["value"] + "\n"
    return len(tokenizer.encode(full_text, add_special_tokens=False))


def truncate_conversation(conversation, tokenizer, max_total_tokens=1536):
    """Keep a prefix of complete user-assistant pairs within the token limit.

    Returns (truncated_conversation, was_truncated).
    """
    msgs = conversation.get("conversations") or []
    if not msgs:
        return conversation, False

    pairs = []
    i = 0
    while i < len(msgs):
        if msgs[i].get("from") == "human":
            if i + 1 < len(msgs) and msgs[i + 1].get("from") == "gpt":
                pairs.append((msgs[i], msgs[i + 1]))
                i += 2
            else:
                i += 1
        else:
            i += 1

    if not pairs:
        return conversation, False

    kept_pairs = []
    for user_msg, asst_msg in pairs:
        parts = []
        for prev_user, prev_asst in kept_pairs:
            parts.append(prev_user["value"])
            parts.append(prev_asst["value"])
        parts.append(user_msg["value"])

        tokens = len(tokenizer.encode("\n".join(parts), add_special_tokens=False))

        if tokens > max_total_tokens:
            if not kept_pairs:
                kept_pairs.append((user_msg, asst_msg))
            break

        kept_pairs.append((user_msg, asst_msg))

    was_truncated = len(kept_pairs) < len(pairs)

    new_conversations = []
    for user_msg, asst_msg in kept_pairs:
        new_conversations.append(user_msg)
        new_conversations.append(asst_msg)

    new_conv = dict(conversation)
    new_conv["conversations"] = new_conversations
    return new_conv, was_truncated


def filter_conversations(data, tokenizer, max_total_tokens=1536):
    """Filter and truncate conversations.

    Returns (filtered_data, stats).
    """
    filtered = []
    stats = {
        "total": len(data),
        "non_health_specialty": 0,
        "no_taxonomy": 0,
        "truncated": 0,
        "kept": 0,
    }

    for i, conv in enumerate(data):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(data)} conversations...")
        meta = conv.get("healthchat_meta", {})

        specialty = meta.get("specialty_conversation_classification", 0)
        if specialty == 22 or specialty < 1 or specialty > 21:
            stats["non_health_specialty"] += 1
            continue

        taxonomy = meta.get("taxonomy_messages_classified")
        if not taxonomy or len(taxonomy) == 0:
            stats["no_taxonomy"] += 1
            continue

        total_tokens = count_total_tokens(conv, tokenizer)
        if total_tokens > max_total_tokens:
            conv, was_truncated = truncate_conversation(conv, tokenizer, max_total_tokens)
            if was_truncated:
                stats["truncated"] += 1

        filtered.append(conv)
        stats["kept"] += 1

    return filtered, stats


def main():
    input_path = Path("./raw_data/HealthChat-11K_sharegpt/HealthChat-11K_sharegpt.jsonl")
    output_path = Path("./raw_data/HealthChat-11K_sharegpt/HealthChat-11K_filtered.jsonl")
    stats_path = Path("./raw_data/HealthChat-11K_sharegpt/filter_stats.json")

    print(f"Loading data from {input_path}...")

    data = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))

    print(f"Total conversations loaded: {len(data)}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", trust_remote_code=True)

    print("\n=== Filtering and truncation ===")
    print("Max total tokens: 1536. Over-long conversations are cut on a turn boundary.")

    filtered_data, filter_stats = filter_conversations(
        data,
        tokenizer,
        max_total_tokens=1536,
    )

    print("\nFiltering stats:")
    for key, value in filter_stats.items():
        print(f"  {key}: {value}")

    print(f"\nSaving filtered data to {output_path}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for conv in filtered_data:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    full_stats = {
        "input_count": len(data),
        "filter_stats": filter_stats,
        "final_count": len(filtered_data),
    }

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(full_stats, f, indent=2, ensure_ascii=False)

    print(f"\nSaved stats to {stats_path}")
    print(f"Final dataset size: {len(filtered_data)}")


if __name__ == "__main__":
    main()
