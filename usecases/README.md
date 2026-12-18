# Use cases: train a bot to do a company's job

From a company's website and documents (plus optional example conversations)
to a reviewed training set and a held-out evaluation set, ready to train in
Fireworks Lab.

## Use cases (data, not code)

`templates/*.json`, one per use case: purpose, what to provide, brief fields,
the bot's system prompt, the data recipe and the evaluation rubric.

| id | For |
| --- | --- |
| `company_assistant` | Front-desk Q&A from the website and docs; says when it doesn't know and names the contact |
| `support_agent` | Customer support from FAQs and past tickets; step-by-step fixes; hands off refunds and exceptions |
| `workflow_agent` | One back-office job with JSON output: intake fields and routing to a team, with a short reply |
| `brand_voice` | Drafts and rewrites in the organisation's voice, using only its real facts |

A recipe mixes generation kinds from `prompts/kinds.json` by weight
(`grounded_qa`, `multi_turn`, `out_of_scope`, `safety`, `structured_intake`,
`routing`, `voice_draft`, `voice_rewrite`). Each kind names the check its rows
must pass. A new use case is a new JSON file. A new kind is an entry in
`kinds.json`, plus a check in `quality.check_row` if none of the existing ones
fit.

## Pipeline

```
create_job ─► ingesting ─► ready ─► generating ─► checking ─► review ─► exported
            (crawl in tick)  (estimate)  (teacher, capped)  (verify, dedupe, split)
```

1. **Ingest** (`ingest.py`): the site is crawled by the app's job through
   Möbius's guarded `/api/proxy` (same site only, robots.txt and sitemap
   honoured, page limit 1-40). Pasted text and `.txt/.md/.html/.docx` files
   are read straight away. Navigation, footers, scripts and lines repeated
   across pages are dropped. Text is cut into passages of about 500 tokens,
   each opening with its heading trail. Number tables are skipped, and at
   most 12 passages are taken per page, spread across it.
2. **Personal data**: emails, phone numbers, card numbers, SSNs and IBANs are
   masked in sources, examples and generated rows. The job's contact, role
   mailboxes (hello@, support@...) and addresses on the organisation's own
   domain stay.
3. **Estimate** (`teacher.py`): expected and worst-case teacher tokens and
   USD are computed before anything is spent. The hard cap
   (`settings.max_tokens`, and `max_cost_usd` when set) defaults to the
   worst case.
4. **Generate** (`jobs.py`, in the tick): a teacher model on Fireworks writes
   the rows: GLM 5.3 Flash by default, or GLM 5.3. Every row is grounded in
   one passage and comes with a word-for-word evidence quote, plus
   "don't know, contact X" rows and refusal rows. Up to 3 calls run in
   parallel. A call starts only if it fits under the cap at its worst case. A
   402 (empty balance) stops generation and keeps what was made.
5. **Check** (`quality.py`): length limits, and grounding (key-word support,
   no number missing from the source, the evidence quote must be in the
   source). Fallback rows must name the contact. JSON rows must match the
   form or the route list. The teacher then re-checks grounded answers
   against their passage, looking at names, roles, attribution and numbers.
   Near-duplicate asks are flagged.
6. **Split**: held-out rows come only from clean rows that resemble no other
   row, spread across kinds (or whole passages with `split_by: source`). They
   are never trained on.
7. **Review**: flagged rows wait for a person (accept, edit, reject or move,
   one by one or by flag). An edit re-runs the checks.
8. **Export**: accepted rows as `{messages, metadata}`. The system prompt is
   the first message. `metadata` holds `source_url`, `chunk_id`, `kind`,
   `teacher_model`, `row_id` and `flags`. Export goes to the lab's
   `create_dataset` with `eval_rows` kept separate, plus `train.jsonl` and
   `eval.jsonl` under `usecases/exports/<job>/`.

Jobs are saved after every page and every call. A killed tick or a restart
loses at most the calls in flight; a lease expiry charges those calls at
their worst case, so the cap stays a true upper bound. Anything slow runs in
`jobs.tick()`, never in a request.

## Why the teacher is an open model on Fireworks

Training rows must not come from Claude, Codex/OpenAI or other closed
assistants: their terms forbid using outputs to train competing models.
`teacher.TEACHERS` is an allow-list of open-weight Fireworks models (GLM 5.3
Flash, GLM 5.3), and a job cannot name anything else. The same applies to the
owner's example conversations: use real human conversations, not chatbot
transcripts.

## Who pays

Teacher calls bill the owner's Fireworks account per token (GLM 5.3 Flash:
$0.15 in / $0.50 out per 1M tokens, as of 2026-12-14). The owner starts
generation from the app screen. An agent may start a job whose worst-case
cost is at most `jobs.AGENT_ALLOWANCE_USD` ($0.25). Above that it needs
`owner_approval {approved, owner_message, max_cost_usd}`, and
`max_cost_usd` then becomes the job's cost cap. Every action is in the lab's
audit log.

## Wiring (owned by the app root)

- Routes: `api.route()` under `/usecases/...` (see its docstring).
- Tools: `api.TOOLS`: `usecase_create`, `usecase_status`, `usecase_generate`,
  `usecase_review`, `usecase_export`.
- Runner: `jobs.tick(store, budget_s)` from `tick.py`.
- Agent CLI (scratch store, agent token): `python3 -m usecases.cli estimate|run|export`.

## Tests

`python3 usecases/tests/test_usecases.py` (stdlib only, no network): chunking,
heading attribution, personal data, grounding, row shaping, dedupe and leaks,
split, cost estimate, the hard cap, the 402 stop, a dead tick resumed, agent
approval and the crawl.

## Known limits

- PDFs need a PDF library the platform interpreter doesn't have, so paste
  their text for now.
- Sites that render their text with JavaScript come back nearly empty;
  paste the text instead.
- Grounding uses cheap word-level checks plus a teacher judge. A fluent
  answer that recombines true facts wrongly can still pass, so read a sample
  in review.
- `closed_book` rows teach facts by heart. For large or fast-changing
  document sets use `context_mode: with_context` and give the bot the passage
  at answer time.
