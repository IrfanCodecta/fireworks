# Fireworks Lab evals: is the tuned model better at the job than its base?

An eval asks the base model and the tuned model (a published adapter,
`accounts/<acct>/models/<id>`) to answer the same held-out prompts, which were
never trained on, then scores the answers and reports a verdict.

## Flow

1. `POST /evals/estimate` (tool `estimate_eval`) resolves the examples and
   returns the call count, token and USD estimate (`likely` and `worst`), the
   leak check, and whether an agent needs owner approval. It makes no network calls.
2. `POST /evals` (tool `start_eval`) creates `evals/<id>.json` in app storage
   with a hard `max_cost_usd`. The owner's default cap is the worst-case
   estimate. An agent must pass a cap, and needs `owner_approval` above
   $0.50 (`AGENT_SELF_LIMIT_USD`).
3. The runner job (`harness.tick`) works in batches of 4 parallel calls and
   saves after every batch:
   `queued -> generating -> judging -> completed`. It can also end as
   `stopped`, `capped`, `out_of_credit` (Fireworks 402) or `failed`. Every
   ending keeps what finished, and the report is built from that.
4. `GET /evals/<id>` (tool `eval_status`) returns the summary, the live or
   final report, and events.

## Examples

- `run_id`: the run's dataset held-out split. The tuned model is the run's
  published model, and the base is the run's base.
- `dataset_id` with `base_model` and `tuned_model`: any two Fireworks models.
- `rows`: your own eval rows in the dataset formats. Each row can carry
  `expect: {contains: [...], regex: "...", json_fields: ["a.b"]}`.
- Leak check: any example whose prompt also appears in the dataset's training
  split is dropped and counted.

## Generation

- Temperature is 0.
- `max_tokens` defaults to 512 (range 16-4096).
- `reasoning_effort` defaults to `low`. GLM 5.3 models are thinking-only: `none`
  gets a 400. At the default effort, the base model can spend the whole cap
  thinking and return no answer. `off` omits the field for non-reasoning models.
- Each answer records its text, `finish_reason`, usage (including reasoning
  tokens) and latency.

## Scorers (`scorers.py`, each scores 0-1)

| id | what |
|---|---|
| `exact` | normalized exact match (case, punctuation and articles ignored) |
| `contains` | fraction of `expect.contains` phrases present |
| `regex` | `expect.regex` found |
| `json_fields` | fraction of fields (dotted paths; default: the reference's top-level keys) equal to the reference JSON. Reads fenced JSON. |
| `token_f1` | SQuAD-style word-overlap F1 vs the reference |
| `rouge_l` | longest-common-subsequence F1 vs the reference |
| `stops` | stops correctly: `run_on` (a turn marker such as `<\|user\|>`, `<think>` or `\nUser:` in the text, which is the known failure when training misses the end-of-turn token), `truncated` (hit the cap), `no_answer` (empty, usually because the budget went to thinking) |

## LLM judge (`judge.py`)

- The judge defaults to `accounts/fireworks/models/glm-5p3` and must be a
  Fireworks model. Ids containing claude, anthropic, openai, gpt or codex are
  refused.
- Each example is judged twice, with the base answer first and then the
  tuned answer first. Each call scores both answers 1-5 on every rubric
  criterion and names a winner.
- When both orders agree, that is the outcome. A tie in one order plus a
  winner in the other counts for that winner. Opposite winners count as a
  tie marked `inconsistent`, because the judge followed position rather than
  quality.
- Criterion scores are averaged over both orders.
- The answers inside the prompt are fenced as data. An unparseable judge
  reply is recorded as a judge error and does not count as a verdict.
- Eval records carry `not_for_training: true`. Nothing in the lab builds a
  dataset from `evals/`, so judge outputs never become training data.

## Rubric templates (`rubrics/*.json`)

`general`, `support-bot` (put the company policy in
`rubric_overrides.policy`), `code-review`, `structured-output` (no judge;
`json_fields` decides) and `classification` (no judge; `exact` decides).

`rubric_overrides` may replace `policy`, `criteria`, `automatic`, `primary`,
`judge`, `expect`, `name` and `description`.

## Report (`report.py`)

- `verdict`: `level` is one of `better`, `probably_better`, `no_difference`,
  `probably_worse`, `worse` or `insufficient`. The level comes from a
  two-sided sign test over wins and losses (p < 0.05 for `better`/`worse`,
  p < 0.3 for the "probably" levels, fewer than 3 examples is
  `insufficient`). It also carries `wins`, `ties`, `losses`, `p_value`,
  `warnings`, `ship_ready` (better or probably better, with no run-on or
  no-answer problem in the tuned model) and `line`, a sentence for the UI.
- `criteria`: the judge's mean score per criterion for base and tuned, and
  the delta.
- `automatic`: the mean of each scorer for base and tuned.
- `stops`, `latency` (mean, p50, p90), `usage` and `errors`.
- `worst`: up to 5 examples, side by side, where the tuned model lost or
  failed to stop. `best`: up to 3 examples it won.
- `examples`: every compared example.

`fixtures/sample_eval_status.json` and `fixtures/sample_eval_list.json` are
synthetic UI examples from the test harness. They use a fake client and four
held-out prompts, not real evaluations or benchmarks.

## Tests

`python3 -m pytest -q evals/test_evals.py` from the app folder. It needs no
network.
