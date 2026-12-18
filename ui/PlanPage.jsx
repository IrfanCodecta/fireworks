import { useEffect, useMemo, useState } from 'react'
import { Callout, Problem, Sheet, Spinner, TopBar, Who, fmtAgo, fmtTokens, fmtUsd, shortModel, useAsync } from './common.jsx'
import { LENGTHS, LRS, RANKS, Stepper, paramErrors } from './Wizard.jsx'
import { DataCheck } from './DataDoctor.jsx'

const HELD = [0, 0.1, 0.2, 0.3]

function Field({ id, label, changed, help, error, children }) {
  return (
    <div className="fx-param">
      <label className="fx-label" htmlFor={id}>{label}{changed && <span className="fx-changed">changed</span>}</label>
      <div className="fx-param-ctl">{children}</div>
      {help && <p className="fx-help">{help}</p>}
      {error && <p className="fx-err" role="alert">{error}</p>}
    </div>
  )
}

// An agent's proposed run: the owner reads what it learns from, may change any
// setting (the cost follows live), then starts or rejects it.
export default function PlanPage({ api, state, run, refresh, reload, home, go, conn }) {
  const plan = run.plan || {}
  const proposed = plan.proposed || { label: run.label, base_model: run.base_model, params: run.params, eval_fraction: 0.1 }
  const ds = plan.dataset || {}
  const [label, setLabel] = useState(run.label)
  const [model, setModel] = useState(run.base_model)
  const [params, setParams] = useState({ ...run.params })
  const [held, setHeld] = useState(proposed.eval_fraction ?? 0.1)
  const [datasetId, setDatasetId] = useState(run.dataset_id)   // a fixed version replaces the proposed dataset
  const [dataCheck, setDataCheck] = useState(null)
  const [est, setEst] = useState(null)
  const [limit, setLimit] = useState('')
  const [agree, setAgree] = useState(false)
  const [rejecting, setRejecting] = useState(false)
  const [reason, setReason] = useState('')
  const estimate = useAsync()
  const start = useAsync()
  const reject = useAsync()

  const models = state.catalog?.models || []
  const info = models.find((m) => m.id === model)
  const errs = paramErrors(params, state.limits, info)
  const valid = Object.keys(errs).length === 0
  const changed = (k) => String((proposed.params || {})[k]) !== String(params[k])
  const set = (k, v) => setParams((p) => ({ ...p, [k]: v }))
  const body = useMemo(() => ({ dataset_id: datasetId, base_model: model, params, eval_fraction: held }), [datasetId, model, params, held])

  // Re-estimate whenever a setting changes (debounced so typing stays smooth).
  useEffect(() => {
    if (!valid) return undefined
    let live = true
    const t = setTimeout(() => {
      estimate.run(async () => {
        const out = await api.estimate(body)
        if (!live) return
        setEst(out)
        if (!out.free && out.cost_usd != null) setLimit((l) => l || String(Math.max(0.5, Math.ceil(out.cost_usd * 150) / 100).toFixed(2)))
      })
    }, 350)
    return () => { live = false; clearTimeout(t) }
  }, [body, valid]) // eslint-disable-line react-hooks/exhaustive-deps

  const paid = est && !est.free
  const limitNum = Number(limit)
  const limitOk = !paid || (Number.isFinite(limitNum) && limitNum >= (est?.cost_usd || 0))
  const dataBlocked = dataCheck?.dataset_id === datasetId && dataCheck.blocking
  const canStart = conn.ready && valid && est && !estimate.busy && !est.warning && limitOk && (!paid || agree) && !start.busy && !dataBlocked
  const steps = est?.total_steps || 0
  const ranks = RANKS.filter((r) => !info?.servable_after_tuning || r <= 64)
  const lengths = LENGTHS.filter((l) => !info?.training_context || l <= info.training_context)

  async function doStart() {
    const out = await start.run(() => api.startPlan(run.id, {
      label: label.trim() || run.label, base_model: model, params, eval_fraction: held,
      dataset_id: datasetId !== run.dataset_id ? datasetId : undefined,
      confirm_paid: paid ? { approved: true, max_cost_usd: limitNum } : undefined,
    }))
    if (out) { window.mobius?.signal?.('item_created', { type: 'run' }); refresh(); reload() }
  }
  async function doReject() {
    const out = await reject.run(() => api.rejectPlan(run.id, reason.trim() || undefined))
    if (out) { setRejecting(false); refresh(); home() }
  }

  return (
    <div className="fx-page">
      <TopBar title="Review plan" sub={run.label} onBack={home} />

      <section className="fx-plan is-flat" aria-label="Who proposed it">
        <div className="fx-plan-who">
          <Who by={plan.proposed_by} verb="Proposed by" />
          <span>· {fmtAgo(plan.proposed_at || run.created_at)}</span>
        </div>
        {plan.note && <p className="fx-plan-note is-full">{plan.note}</p>}
        {plan.why === 'paid' && <p className="fx-small">This run bills your Fireworks account, so it always waits for you.</p>}
        {plan.agent_says_owner_approved && (
          <p className="fx-small">The agent says you approved: “{plan.agent_says_owner_approved.owner_message}”{plan.agent_says_owner_approved.max_cost_usd != null ? ` (up to ${fmtUsd(plan.agent_says_owner_approved.max_cost_usd)})` : ''}. It still starts only when you tap Start.</p>
        )}
      </section>

      <section className="fx-panel" aria-labelledby="fx-plan-data">
        <h2 className="fx-h3" id="fx-plan-data">What it learns from</h2>
        <p className="fx-p">
          {datasetId !== run.dataset_id ? (est?.dataset?.name || 'Fixed version') : (ds.name || run.dataset_name)}: <strong className="fx-strong">{est?.dataset?.counts?.train ?? ds.counts?.train} to train on</strong>, {est?.dataset?.counts?.eval ?? ds.counts?.eval} held out to check it
          {ds.approx_tokens?.train ? ` · about ${fmtTokens(ds.approx_tokens.train)} tokens` : ''}.
        </p>
        {(ds.samples || []).length > 0 && (
          <div className="fx-samples">
            {ds.samples.map((s, i) => (
              <div key={i} className="fx-chat">
                <div className="fx-bubble is-user">{s.prompt}</div>
                <div className="fx-bubble is-assistant">{s.answer}</div>
              </div>
            ))}
          </div>
        )}
        <DataCheck api={api} datasetId={datasetId} maxSeqLen={params.max_seq_len} baseModel={model} onResult={setDataCheck}
          onVersion={async (id) => { await refresh(); setDatasetId(id) }}
          onSetting={(p) => setParams((x) => ({ ...x, ...p }))} />
        {datasetId !== run.dataset_id && <p className="fx-small">You’ll start on the fixed version; the agent’s original dataset stays as it was.</p>}
      </section>

      <section aria-labelledby="fx-plan-set" className="fx-section">
        <h2 className="fx-h2" id="fx-plan-set">Settings</h2>
        <div className="fx-params">
          <Field id="fx-p-name" label="Name" changed={label.trim() !== proposed.label}>
            <input id="fx-p-name" className="fx-input" maxLength={80} value={label} onChange={(e) => setLabel(e.target.value)} />
          </Field>
          <Field id="fx-p-model" label="Base model" changed={model !== proposed.base_model}
            help={info ? `${info.free ? 'Free to train' : `$${info.train_price} per 1M tokens`} · ${info.servable_after_tuning ? 'usable in Möbius after training' : 'training only, not usable in Möbius'}` : null}>
            <select id="fx-p-model" className="fx-select" value={model} onChange={(e) => setModel(e.target.value)}>
              {!models.some((m) => m.id === model) && <option value={model}>{shortModel(model)}</option>}
              {models.map((m) => <option key={m.id} value={m.id} disabled={!m.free && m.train_price == null}>{m.name}{m.free ? ' (free)' : ''}</option>)}
            </select>
          </Field>
          <Field id="fx-p-epochs" label="Passes over the data" changed={changed('epochs')} error={errs.epochs}>
            <Stepper id="fx-p-epochs" value={params.epochs} min={1} max={state.limits?.epochs?.[1] || 20} onChange={(v) => set('epochs', v === '' ? '' : Number(v))} />
          </Field>
          <Field id="fx-p-lr" label="Learning speed" changed={changed('learning_rate')} error={errs.learning_rate}>
            <select id="fx-p-lr" className="fx-select" value={String(params.learning_rate)} onChange={(e) => set('learning_rate', Number(e.target.value))}>
              {!LRS.some((l) => l.v === Number(params.learning_rate)) && <option value={String(params.learning_rate)}>{Number(params.learning_rate).toExponential(0)}</option>}
              {LRS.map((l) => <option key={l.v} value={String(l.v)}>{l.label} · {l.v}</option>)}
            </select>
          </Field>
        </div>
        <details className="fx-more">
          <summary>More settings{['lora_rank', 'batch_size', 'max_seq_len', 'checkpoint_every', 'auto_stop'].some(changed) || held !== proposed.eval_fraction ? ' (changed)' : ''}</summary>
          <div className="fx-params">
            <Field id="fx-p-rank" label="Add-on size (LoRA rank)" changed={changed('lora_rank')} error={errs.lora_rank}
              help={info?.servable_after_tuning ? '64 is the most Möbius can use.' : null}>
              <select id="fx-p-rank" className="fx-select" value={String(params.lora_rank)} onChange={(e) => set('lora_rank', Number(e.target.value))}>
                {!ranks.includes(Number(params.lora_rank)) && <option value={String(params.lora_rank)}>{params.lora_rank}</option>}
                {ranks.map((r) => <option key={r} value={String(r)}>{r}</option>)}
              </select>
            </Field>
            <Field id="fx-p-batch" label="Examples per step" changed={changed('batch_size')} error={errs.batch_size}>
              <Stepper id="fx-p-batch" value={params.batch_size} min={1} max={state.limits?.batch_size?.[1] || 128} onChange={(v) => set('batch_size', v === '' ? '' : Number(v))} />
            </Field>
            <Field id="fx-p-len" label="Longest example (tokens)" changed={changed('max_seq_len')} error={errs.max_seq_len}>
              <select id="fx-p-len" className="fx-select" value={String(params.max_seq_len)} onChange={(e) => set('max_seq_len', Number(e.target.value))}>
                {!lengths.includes(Number(params.max_seq_len)) && <option value={String(params.max_seq_len)}>{params.max_seq_len}</option>}
                {lengths.map((l) => <option key={l} value={String(l)}>{l.toLocaleString()}</option>)}
              </select>
            </Field>
            <Field id="fx-p-held" label="Held out for checking" changed={held !== proposed.eval_fraction}
              help="Never trained on; the held-out curve shows real learning (at most 50 rows).">
              <select id="fx-p-held" className="fx-select" value={String(held)} onChange={(e) => setHeld(Number(e.target.value))}>
                {!HELD.includes(held) && <option value={String(held)}>{Math.round(held * 100)}%</option>}
                {HELD.map((h) => <option key={h} value={String(h)}>{h === 0 ? 'None' : `${Math.round(h * 100)}%`}</option>)}
              </select>
            </Field>
            <Field id="fx-p-ckpt" label="Save a checkpoint every" changed={changed('checkpoint_every')} error={errs.checkpoint_every}
              help="Steps between saved versions you can pick from later. 0 saves only the final model.">
              <Stepper id="fx-p-ckpt" value={params.checkpoint_every ?? 0} min={0} max={Math.max(1, steps || 1000)} onChange={(v) => set('checkpoint_every', v === '' ? '' : Number(v))} />
            </Field>
            <Field id="fx-p-auto" label="Stop automatically when it stops improving" changed={!!params.auto_stop !== !!(proposed.params?.auto_stop ?? true)}
              help="Stops once the held-out check hasn’t improved for three checks, and keeps the best version saved.">
              <div className="fx-seg" role="group" aria-label="Stop automatically when it stops improving" id="fx-p-auto">
                <button type="button" aria-pressed={!!params.auto_stop} onClick={() => set('auto_stop', true)}>On</button>
                <button type="button" aria-pressed={!params.auto_stop} onClick={() => set('auto_stop', false)}>Off</button>
              </div>
            </Field>
          </div>
        </details>
      </section>

      <section className="fx-panel fx-costline" aria-live="polite">
        {!valid ? <span className="fx-small">Fix the highlighted setting to see the cost.</span>
          : !est ? <Spinner label="Working out steps and cost…" />
            : (
              <>
                <div className="fx-cost">
                  <strong>{est.free ? 'Free' : fmtUsd(est.cost_usd)}</strong>
                  <span className="fx-small">{steps} steps · about {Math.round(2 + steps * 0.25)}–{Math.round(3 + steps)} min{estimate.busy ? ' · updating…' : ''}</span>
                </div>
                {!est.free && <span className="fx-small">{est.tokens_exact ? '' : 'About '}{fmtTokens(est.tokens_trained + est.tokens_evaluated)} tokens at ${est.price_per_million} per 1M, billed to your Fireworks account.</span>}
                {est.warning && <Callout tone="bad">{est.warning}</Callout>}
              </>
            )}
        {estimate.error && <Problem text={estimate.error} title="This plan can’t start as set" />}
        {paid && (
          <>
            <div className="fx-field">
              <label className="fx-label" htmlFor="fx-p-limit">Spending limit (USD)</label>
              <input id="fx-p-limit" className={`fx-input${limitOk ? '' : ' is-bad'}`} inputMode="decimal" value={limit} onChange={(e) => setLimit(e.target.value.replace(/[^0-9.]/g, ''))} />
              {!limitOk && <p className="fx-err">Set at least {fmtUsd(est.cost_usd)}, the estimate.</p>}
            </div>
            <label className="fx-check">
              <input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} />
              <span>I understand this bills my Fireworks account about {fmtUsd(est.cost_usd)}.</span>
            </label>
          </>
        )}
      </section>

      {!conn.ready && <Callout tone="warn" title="Connect Fireworks to start" action={<button type="button" className="fx-btn fx-btn-primary" onClick={() => go({ name: 'settings' })}>Open settings</button>} />}
      {start.error && <Problem text={start.error} title="The run didn’t start" onConnect={() => go({ name: 'settings' })} />}

      <div className="fx-foot">
        <button type="button" className="fx-btn fx-btn-secondary" onClick={() => { reject.setError(''); setRejecting(true) }}>Reject</button>
        <button type="button" className="fx-btn fx-btn-strong" disabled={!canStart} onClick={doStart}>
          {start.busy ? <Spinner label="Starting…" /> : 'Start training'}
        </button>
      </div>

      <Sheet open={rejecting} title="Reject this plan?" onClose={() => setRejecting(false)}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={reject.busy}>Keep it</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" onClick={doReject} disabled={reject.busy}>{reject.busy ? 'Rejecting…' : 'Reject'}</button>
        </>}>
        <p className="fx-p">Nothing trains. The agent sees that you rejected it.</p>
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-p-reason">Reason for the agent (optional)</label>
          <input id="fx-p-reason" className="fx-input" maxLength={300} value={reason} onChange={(e) => setReason(e.target.value)} />
        </div>
        {reject.error && <p className="fx-err" role="alert">{reject.error}</p>}
      </Sheet>
    </div>
  )
}
