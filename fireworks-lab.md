# Fireworks Lab — fine-tune models on Fireworks from an agent

Use this when the owner asks to fine-tune (LoRA) an open model, check a
training run, or put a tuned model into the Möbius model picker. Fireworks Lab
(app slug `fireworks`) owns the Fireworks connection, datasets, the training
loop, curves, publishing and an audit log. Never call Fireworks training APIs
yourself and never install the official `fireworks` SDK: the app does the work
through the key vault and records what you did.

## Who decides: plans

The owner decides what trains. `fireworks_start_run` either starts a run or
creates a **plan** (status `planned`) that waits in Fireworks Lab under
"Waiting for you":

- Free-tier bases (`list_models` → `free: true`, today GLM 5.3 Flash and
  Inkling 2 Small) start at once while the owner's setting is "Start free runs
  automatically" (the default). With "Always ask me" they become plans.
  `fireworks_status` → `settings.agent_runs` (`auto_free` | `always_ask`) and
  `policy` say which applies. Fireworks allows one active free run per base.
- Every paid run becomes a plan, always. Before asking, tell the owner the base
  model, dataset (rows, held-out rows), settings and `estimate_run`'s
  `cost_usd`. `owner_approval: {approved, owner_message: "<their exact words>",
  max_cost_usd}` is shown on the plan but never starts it: the owner taps Start
  and sets the spending limit there.
- Pass `note`: one or two sentences on what the run should teach and why these
  settings. The plan shows it with the dataset summary (rows, held-out, three
  sample rows, token and cost estimate) and a link to your chat.
- The owner may change the base model, epochs, learning rate, LoRA rank, batch
  size, max length, held-out share, checkpoint frequency and name, then Start
  or Reject. Only the owner can start, reject or change the setting; you cannot.
- `fireworks_run_status` with the run id reports `plan_status` (`planned`,
  `started`, `auto_started`, `rejected`) and `plan_summary` with the owner's
  changes (for example "epochs 3 → 2"). Report the decision back; don't poll a
  plan in a tight loop. A rejected plan never runs; its `plan.decision.reason`
  may say why.
- Point the owner at a plan with a card they can open:
  ```mobius-app
  {"app":"fireworks","intent":"run:<run_id>","title":"Training plan: <label>","expand":false,
   "action":{"label":"Review plan","intent":"run:<run_id>"}}
  ```
- Publishing has no standing fee; the tuned model is billed per token when used.
  `infer` is billed per token too.

Every action records who did it (owner on the app screen, or an agent with its
chat id), when, the exact parameters, the dataset hash and the outcome: plan
proposed by, edited by the owner, started or rejected by.

## Workflow

1. `fireworks_status`. If `fireworks_reachable` is false, the owner must open
   Fireworks Lab and approve its key request (a dialog over the app). You
   cannot approve it; say so plainly.
2. `fireworks_list_models`. Prefer a `free` base that is
   `servable_after_tuning` (GLM 5.3 Flash) if the owner wants to use the result
   in Möbius. Other bases are training-only: say so before starting.
3. `fireworks_upload_dataset` with `path` (JSONL under /data), `rows`, or
   `starter: true`. Report rejected rows (line + reason). Rows:
   `{messages: [...]}` ending with the assistant answer, `{prompt,
   completion}`, or Alpaca `{instruction, input, output}`. Only the final
   assistant message is trained; the end-of-turn token is trained with it so the
   tuned model stops after its answer.
4. `fireworks_estimate_run` with `params` (defaults: epochs 3,
   learning_rate 1e-4, lora_rank 16, batch_size 8, max_seq_len 4096,
   eval_every 5, schedule linear, auto_stop true). Keep `lora_rank` ≤ 64 to
   publish. `auto_stop: false` trains every planned step (see "Automatic stop").
5. `fireworks_start_run` with a `note` (see "Who decides"). It returns at
   once, either queued or as a plan waiting for the owner. Once started, the
   app's background runner (once a minute) prepares data, trains, evaluates on
   the held-out rows and saves the adapter. A small run on GLM 5.3 Flash takes
   roughly 5-20 minutes; the first step warms up for 1-3 minutes.
6. `fireworks_run_status` with `run_id` for progress, loss, eval loss, ETA,
   cost so far and events. Do not poll in a tight loop; once every few minutes
   is plenty, or tell the owner to watch the run page. Once the run has
   finished, relay its `report` (below) in its own words.
7. `fireworks_publish_model` with `run_id`, a `model_id` (lowercase, digits,
   hyphens) and a `label` for the picker. It creates the model, loads it on
   Fireworks serverless (max 3 per base model; unload one if full) and adds it
   to the picker. If the picker API is not live yet, the model still works by
   id and is added automatically after Möbius restarts.
8. Check it: `fireworks_infer` with `run_id` and `model: "tuned"` (and
   `"base"` to compare), temperature 0.

9. Evaluate: `fireworks_estimate_eval` with `run_id`, then `fireworks_start_eval`
   with `max_cost_usd` (agents may go up to $0.50 alone; above that pass
   `owner_approval` like `start_run`), then `fireworks_eval_status`. Report the
   verdict line, warnings and worst examples. Eval outputs are never training data.

`fireworks_stop_run` stops a run and keeps what was trained (publishable).
`fireworks_publish_model` with `action: "unpublish"` (and `publish_id` or
`model`) unloads a model and removes it from the picker. `checkpoint_every: N`
in `params` also saves the adapter every N steps; `run_status` lists
`checkpoints` with the held-out loss at each and `best: true` on the lowest,
and `publish_model` takes `step` to publish one of those instead of the last.

On the run page the owner can also Continue training (one more pass or N
steps) from the run's saved training state (weights and optimizer, kept for
about 30 days), Try the base and tuned models side by side, Score it (the eval
harness), pick a checkpoint, rename, publish and unpublish. Continue is an
owner action; runs that finished before the state was kept can't continue.

## Models in the picker

Published models join the picker (the Brain in a chat) by themselves. To hide
one there, or to let one run background tasks and set its order, the owner
opens **Choose models for chats and background tasks** on Fireworks Lab's home
or settings screen; Settings then no longer lists Fireworks. A Möbius that
does not have that row yet keeps these choices in Settings › AI providers ›
Fireworks. Only the owner can change them.

## Automatic stop

`params.auto_stop` (default true for new runs; runs from before it existed
have it off) stops a run once held-out loss stops improving: three held-out
checks after its best without a gain over 0.5% (or two, if it is clearly
worse by 2%+), never before max(3 checks' worth of steps, a fifth of the run),
and on a continuation only after three checks of its own. While it is on,
each held-out check waits for its result before training on, and every new
lowest held-out loss is saved as a version named `b<step>`, so the best
version always exists. The run ends `stopped` with `auto_stopped: {at_step,
best_step, plateau_step, pattern, planned_steps}`, an event and a
`run_auto_stopped` audit entry; its report headline reads "Stopped
automatically at step N, best was step M". Runs without held-out rows never
stop early. The owner can turn it off in plan review or the wizard's Advanced
settings; pass `auto_stop: false` only when they ask.

## End-of-run report: `report`

While a run trains, the app shows only progress (no verdict). When it
finishes (completed or stopped; again after Continue training) the background
job writes one report, and `run_status` returns it as `report` (null while
running, `{status: "preparing"}` for the minute before it is written):

- `verdict: {headline, line, suggestion, pattern, tone, plateau_step}`, from
  the stored training and held-out loss (`lab.training_health`). `headline`
  is "Learned well", "Stopped automatically at step N, best was step M",
  "Stopped improving at step N", "Stopped improving at step N, then memorized", "Didn't learn" (suggests a higher learning rate or
  checking the data), "Unstable" (suggests a lower learning rate) or "Too short
  to judge". Training loss is compared as rolling medians (single batches are
  noisy); held-out differences under 0.5% count as noise.
- `recommended: {step, eval_loss, name}`: the saved version to publish, the
  lowest held-out loss but the earliest one within noise of it. The run page
  has a "Publish & score step N" button for it; pass `step` to `publish_model`
  only when the owner asks you to publish.
- `samples: {status, items[{question, expected, answer, finish, step}], step,
  model, blocked}`: real answers to the first 3 held-out questions (temperature
  0, at most 200 tokens, billed per token), from a **published** version of the
  run (the recommended one when it is published). `status` is
  `after_publish` (nothing published yet), `writing`, `ready`, `blocked` (out
  of credits: the owner adds credits) or `none` (no held-out rows). A saved
  version that is not published can't answer: Fireworks takes over a minute to
  load it before the first byte and the key vault stops waiting at 60 s
  (probed 2026-12-15: every streamed try on the session and standalone sampler
  routes failed; the Tinker `asample` futures route is not served). Don't try
  to sample checkpoints yourself.

- `score`: publishing the recommended version (the report's "Publish &
  score" button, or `publish_model` with that `step`; `score: false` skips it)
  starts one small eval of it against its base model, once it is live: up to
  8 held-out examples, the `code-review` rubric for review-style data
  (answers citing file:line) else `general`, capped at the owner's
  `auto_score_max_usd` (default $0.50, set in Settings). `score: {status,
  eval_id, step, verdict{line, level, wins, ties, losses}, cost_usd}`;
  `out_of_credit` means Fireworks refused to bill it (the owner adds
  credits), `not_started` carries the reason. Older publications are never
  scored automatically; use `start_eval` (or the owner's Score it) for them.

Quote `headline`, `line` and `suggestion`; never publish or stop on the
owner's behalf because of them.

## Building a dataset from a company's website or documents

`fireworks_usecase_create` (no arguments lists the templates and the brief
fields each needs; with `template_id`, `brief`, `urls`/`texts`/`files` it
starts a job that reads the sources), `fireworks_usecase_status` (estimate,
progress, rows to review), then `fireworks_usecase_act` with `action:
"generate"` (teacher model writes the examples; billed per token; above $0.25
worst case needs `owner_approval`), `"review"` (accept, reject, edit or move
rows) and `"export"` (creates a Fireworks Lab dataset; held-out rows stay held
out). Then continue at step 4.

## Data check (the data doctor)

Data quality is the biggest lever on a fine-tune, so every dataset gets a free,
deterministic check. `fireworks_upload_dataset` returns it as `data_check`;
`fireworks_upload_dataset {dataset_id}` checks an existing one (add
`max_seq_len` and `base_model` to check against a run's settings);
`fireworks_status` lists each dataset's `check.headline`. Report the
`headline` and each finding's `line` in its own words, worst first.

Findings (`findings[]`: `code`, `severity` block | warn | info, `line`,
`rows`, `fixes[{id, label, kind?}]`, a few `examples`):
`broken` (empty or symbol-only question/answer) and `leakage` (a held-out
question nearly repeats a training one) **block**: runs and plans on that
dataset are refused until fixed. Warnings: `duplicate`, `contradiction`
(same question, materially different answers), `length_outlier`,
`too_long` (longer than the Longest example setting; skipped in training),
`repeated_answer` (one answer text on 40%+ of rows). Info: `thin_coverage`,
`skipped`. `size.line` says whether the set is big enough, using a past run
on this data when there is one (e.g. "learned what it could by step 40, then
memorized").

Fixes never edit a dataset: `fireworks_upload_dataset {dataset_id, fix:
"<id>"}` saves a new version ("<name> · version N", `parent_id`) without the
flagged rows and returns its check; the audit log records who fixed what.
Fix ids: `drop_broken`, `drop_leaks`, `drop_duplicates`, `keep_longer` /
`keep_later` (contradictions: tell the owner both answers first),
`drop_outliers`, `drop_too_long`, `thin_repeated`. A fix of `kind: "setting"`
(`raise_max_len`) means pass that `max_seq_len` in the run's params instead.
Prefer asking the owner before removing many rows. Train on the new version's
id.

**Writing more examples** (`kind: "grow"`, optional and paid):
`fireworks_upload_dataset {dataset_id, grow: {n, estimate_only: true}}`
gives the cost first; `grow: {n, seed_rows?}` has GLM 5.3 Flash (open
weights, on the owner's Fireworks account; never Claude, Codex or OpenAI
output) write n (≤ 50) examples like the dataset's own, with a hard cost
cap. Agents may start up to $0.25 worst case alone; above that pass
`owner_approval {approved, owner_message: their exact words, max_cost_usd}`.
Writing runs in the background; out of credits (402) stops it and keeps what
was written. Every written example waits for the owner's review in
Fireworks Lab (accept, edit or reject); only accepted ones become a new
version, and only the owner adds them. Nothing trains on them before.

## Statuses

Plan: `planned → queued` (owner started it) or `planned → rejected`.

Run: `queued → preparing → starting → training → saving → completed`, or
`stopping → saving → stopped`, or `failed` (with `error` in plain words).
Continuing a finished run: `resuming → training → saving → completed`. A run
with `waiting` set is paused for a reason it names (key approval, a busy free
slot, Fireworks busy) and continues by itself.

Publication: `queued → promoting → loading → deploying → published`
(`picker.state`: `registered`, or `waiting_restart`), and `unpublishing →
unpublished`.

`waiting` can also say the Fireworks key is locked (the owner unlocks it in
Settings › Keys) or the Fireworks account is out of credits (the owner adds
credits at fireworks.ai). Both resume by themselves; tell the owner, don't retry.

## Service routes (for the app screen and other code)

`/api/apps/<id>/service/<route>` with the app token; JSON in and out; errors
are `{error}` with a 4xx/5xx status. Every call returns within 15 s; long work
is done by the once-a-minute job.

| Route | Request → response |
| - | - |
| `GET state` | `{settings, connection {account, key}, catalog {models, prices_as_of}, datasets, runs, publishes, audit, defaults, limits}` |
| `POST connection` | `{key_status?, refresh_models?}` → `{ok, error?, connection, catalog}` (stores the key answer, checks the account) |
| `GET fireworks/sessions` / `POST fireworks/sessions/end {session_id}` | training sessions on the account (with `run_id` when ours) / end one |
| `GET fireworks/loaded` / `POST fireworks/unload {deployed_name}` | loaded adapters with `base_model` / unload one |
| `POST datasets/validate {text\|rows, eval_fraction}` | `{valid, rejected, errors[{line, error}], split, approx_tokens}` |
| `POST datasets {name, text\|rows\|starter, eval_fraction, eval_rows?}` | dataset summary `{id, counts, sha256, errors, preview}` |
| `GET datasets/<id>` | summary + first 20 train/eval rows |
| `POST estimate {dataset_id, base_model, params, eval_fraction?}` | `{total_steps, eval_steps, tokens_trained, cost_usd, free, servable_after_tuning, …}` |
| `POST runs {dataset_id, base_model, label?, params, confirm_paid?{approved, max_cost_usd}}` | run summary (status `queued`; an agent's request may be `planned`) |
| `POST runs/<id>/plan/start {label?, base_model?, params?, eval_fraction?, confirm_paid?}` / `POST runs/<id>/plan/reject {reason?}` | owner only: start (with changes) or reject a plan |
| `POST runs/<id>/continue {epochs: 1 \| steps: N, dry_run?, confirm_paid?}` | owner only: estimate (dry_run) or continue a finished run |
| `GET settings` / `POST settings {agent_runs: auto_free\|always_ask}` | owner setting for agent runs |
| `GET runs/<id>` | summary + `metrics[{step, loss, lr, tokens, seconds}]`, `evals[{step, loss}]`, `events`, `checkpoints`, `estimate`, `approval`, `publishes`, `report` |
| `POST runs/<id>/stop` / `POST runs/<id>/rename {label}` | stop request / new name |
| `POST publish {run_id, model_id, label, step?}` / `POST unpublish {publish_id}` | publication record |
| `POST compare {run_id, prompt?, sides?: [base, tuned]}` | `{rows[{prompt, expected, base{text, finish_reason}, tuned{…}}]}` |
| `GET audit?limit=` | `{audit[{t, action, by{kind, chat_id?, helper}, …exact parameters, outcome}]}` |
| `/evals/…` | see `evals/README.md` (rubrics, estimate, start, list, get, stop) |
| `/usecases/…` | see `usecases/README.md` (templates, jobs, rows, review, export) |
| `GET datasets/<id>/doctor?max_seq_len=&base_model=` / `POST datasets/<id>/doctor/fix {fix}` | data check / new fixed version (`datadoctor/api.py`) |
| `POST datasets/<id>/grow/estimate {n}` / `POST datasets/<id>/grow {n}` / `GET datasets/<id>/grow` / `POST grow/<job>/review {actions}` / `POST grow/<job>/apply` / `POST grow/<job>/cancel` | write more examples, review queue (owner), add accepted rows as a new version |

