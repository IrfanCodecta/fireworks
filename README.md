# Fireworks Lab

Fine-tune open models with LoRA on your own Fireworks account, watch training
and held-out loss live, and publish the tuned model to the Möbius model picker.
It also registers Fireworks as a model provider (GLM 5.3 and GLM 5.3 Flash)
for chats, helpers and Review Bot.

- **Board**: home shows plans waiting for you, runs training now, your
  published models (Try / Unpublish) and history. Ask an agent in any chat to
  train a model; "Set up manually" opens the step-by-step wizard.
- **Plans**: an agent's `fireworks_start_run` becomes a plan with all settings,
  the dataset summary and the cost estimate. You edit any setting and Start or
  Reject. Settings › "When an agent wants to train": start free runs
  automatically (default) or always ask. Paid runs always wait for you.
- **Run page**: status, one loss chart (training and held-out), Stop,
  Continue training from the saved state, saved versions with held-out loss
  (best marked) to publish, Try it (base vs tuned), Score it (eval harness),
  rename, training data, and Details (events, record, activity).
- **Connect**: the app asks the key vault for the `fireworks` key on
  `api.fireworks.ai` (inference, serverless training, account and adapter
  management). The key never reaches the app.
- **Data**: paste or upload JSONL (`{messages}`, `{prompt, completion}`,
  Alpaca rows) or use the built-in starter set; row-level validation and a
  held-out split (default 10%, max 50 rows).
- **Run**: base models come live from Fireworks with "Free to train" and
  "Usable in Möbius after training" badges; settings, a review screen with the
  cost estimate, then Start. Paid runs need an explicit approval.
- **Runner**: `tick.py` runs once a minute and advances every run from its
  saved state for ~50 s (tokenize with the model's own chat template, open the
  session, pipelined forward_backward + optim_step, held-out forward passes,
  heartbeats, save, end the session). Closing the app or restarting Möbius
  loses nothing.
- **Models in Möbius**: choose which of the app's models the chat model picker
  shows and which one runs background tasks, in a Möbius sheet over the app
  (a Möbius without that sheet keeps these choices in Settings)
- **Publish**: promote → load on Fireworks serverless → add to the picker
  (`runtime_models`). Unpublish unloads and removes it.
- **Agents**: `fireworks_*` tools and the `fireworks-lab` skill. Every action
  is in the Activity log with who did it (owner or agent + chat), when, the
  exact settings, dataset hash, estimate and outcome.

Tests: `python3 -m pytest -q test_lab.py evals/test_evals.py usecases/tests/test_usecases.py`.
