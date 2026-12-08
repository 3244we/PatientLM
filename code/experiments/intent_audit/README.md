# Structured-intent audit

Reproduces the appendix table "Human audit of structured-intent construction on 100 cases." (turn-function agreement,
omissions, hallucinations, profile leaks and profile fit) and the 6.4% omission figure cited in the method section.

The human annotations are not included in this repository. The scripts below draw the same 100 cases and write blank
annotation sheets; `analyze_intent_audit.py` computes the table from completed sheets.

## Commands

```bash
# 1. Draw 50 HealthBench and 50 HealthChat evaluation cases (seeds 20261106 / 20261107) and write blank sheets.
#    HealthChat rows come from data/evaluation/sample_test.jsonl (code/tools/rebuild_healthchat_data.sh).
python code/experiments/intent_audit/sample_cases.py --out-dir results/intent_audit/annotation_sheets

# 2. Fill in the annotation columns (format below), then compute the table (CPU only).
python code/experiments/intent_audit/analyze_intent_audit.py results/intent_audit/annotation_sheets \
  --output results/intent_audit/report.md
```

`sample_cases.py` re-implements the seeded .NET `System.Random` generator used by the original PowerShell sampling
script, so it selects the same cases. Because the rebuilt HealthChat intents are regenerated (see
`data/healthchat/README.md`), the HealthChat disclosure items and profiles in the sheets differ in wording from the
audited ones; case ids and user turns are the same.

## Annotation format

Both files are UTF-8 CSV (a BOM is accepted).

`annotation_turns.csv`: one row per user turn (turns whose controller action is `terminate` are left out).

| Column | Content |
|---|---|
| `dataset` | `healthbench` or `healthchat` |
| `case_id`, `turn` | case id and 1-based turn index |
| `user_text` | the source user turn |
| `label_source` | `pipeline_llm` (HealthBench: our LLM labeler) or `healthchat_source` (labels released with HealthChat) |
| `model_types` | turn function assigned before annotation: `A`, `B`, `A+B`, `C`, `D` (empty if none) |
| `node_content` | the disclosure item created for the turn (empty if none) |
| `human_types` | HealthBench only: human turn function `A`, `B`, `AB`, `C` or `D`; HealthChat rows: `N/A` |
| `missed_items` | user content (own facts, claims, requests) missing from the item; also content lost because the turn was labeled C/D |
| `missed_level` | `0` none (only non-clinical modifiers lost), `1` minor (a specific detail dropped or blurred), `2` severe (a core fact or request lost, the item is too compressed to reproduce, or a turn with content got no item) |
| `hallucinated_items` | item content that the conversation does not support |
| `halluc_level` | `0` none, `1` minor (inference or over-interpretation, no invented clinical fact), `2` severe (invented symptoms, values, diagnoses, drugs or history) |
| `notes` | free text |

Turn functions (as in the labeling prompt): A = health-related context only, B = health-related request only, AB =
both, C = interaction management only, D = out of scope.
Content that only refers to earlier assistant messages cannot be reproduced in simulation and is not an omission.

`annotation_cases.csv`: one row per case.

| Column | Content |
|---|---|
| `dataset`, `case_id`, `specialty` | case identifiers |
| `system_prompt` | the high-level profile |
| `all_user_turns` | the source user turns |
| `early_leak` | whether the profile reveals clinical facts that should only appear in later disclosure items (items after the first): `0` none (role, abstract domain, goal or request only), `1` scenario-level (a core later fact at diagnosis or scenario level), `2` detailed (ages, durations, values, drug names and doses, symptom combinations, or near-verbatim item facts) |
| `leaked_content` | the leaked content and its turn |
| `profile_fit` | `2` fits the source conversation, `1` minor issues but correct role and goal, `0` wrong role or goal, or important invented content |
| `profile_issues`, `notes` | free text |

## Outputs

`results/intent_audit/report.md` and the same text on stdout. Turn-function agreement uses the 141 HealthBench turns
with both labels (Cohen's kappa over five types and over pop/keep/excluded). The omission denominator is every
HealthBench user turn plus every HealthChat user turn with a disclosure item (235 turns in the paper); HealthChat turns
without an item follow the dataset's own labels, so the generator was not involved. Hallucinations are counted over
the turns with an item (217).
