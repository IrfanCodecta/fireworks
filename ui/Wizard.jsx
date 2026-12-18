import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, FileUpload, Globe, PastedText, Sparkles, Stack } from '@openai/apps-sdk-ui/components/Icon'
import { ACTIVE_RUN } from './api.js'
import { Callout, Kv, Problem, Spinner, TopBar, fmtAgo, fmtTokens, fmtUsd, shortModel, useAsync } from './common.jsx'
import { CheckLine, DataCheck } from './DataDoctor.jsx'

const DRAFT = 'ui-draft.json'
const STEPS = ['Data', 'Model', 'Settings', 'Start']
const MAX_FILE = 8 * 1024 * 1024
export const RANKS = [4, 8, 16, 32, 64, 128]
export const LRS = [
  { v: 2e-5, label: 'Very gentle', hint: '2 × 10⁻⁵' },
  { v: 5e-5, label: 'Gentle', hint: '5 × 10⁻⁵' },
  { v: 1e-4, label: 'Standard', hint: '1 × 10⁻⁴' },
  { v: 2e-4, label: 'Strong', hint: '2 × 10⁻⁴' },
  { v: 5e-4, label: 'Very strong', hint: '5 × 10⁻⁴' },
]
export const LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]
const FORMAT_EXAMPLE = `{"messages":[{"role":"user","content":"What are your opening hours?"},{"role":"assistant","content":"We're open 9–17, Monday to Friday."}]}
{"prompt":"Say hi","completion":"Hi there!"}
{"instruction":"Translate to German","input":"Good morning","output":"Guten Morgen"}`

// ---------------------------------------------------------------- data

function DatasetCard({ ds, onChange }) {
  const pair = ds.preview?.[0] || []
  return (
    <div className="fx-panel">
      <div className="fx-between">
        <div className="fx-grow">
          <div className="fx-h3">{ds.name}</div>
          <div className="fx-small">{ds.counts.train} to train on · {ds.counts.eval} held out for checking · about {fmtTokens(ds.approx_tokens?.train)} tokens</div>
        </div>
        {onChange && <button type="button" className="fx-btn fx-btn-secondary" onClick={onChange}>Change</button>}
      </div>
      {ds.counts.rejected > 0 && <Callout tone="warn">{ds.counts.rejected} row{ds.counts.rejected === 1 ? ' was' : 's were'} skipped because {ds.counts.rejected === 1 ? 'it was' : 'they were'} not valid.</Callout>}
      {pair.length > 0 && (
        <div className="fx-chat is-preview" aria-label="First example">
          {pair.map((m, i) => <div key={i} className={`fx-bubble is-${m.role === 'assistant' ? 'assistant' : 'user'}`}>{m.content}</div>)}
        </div>
      )}
    </div>
  )
}

function Validation({ result }) {
  if (!result) return null
  const blocked = result.valid < 2
  return (
    <div className="fx-panel" aria-live="polite">
      <div className="fx-row">
        <span className={`fx-badge ${blocked ? 'is-warn' : 'is-ok'}`}>{blocked ? 'Not enough examples' : <><Check width={13} height={13} aria-hidden="true" />{result.valid} good examples</>}</span>
        {result.rejected > 0 && <span className="fx-badge is-warn">{result.rejected} with problems</span>}
      </div>
      {!blocked && <p className="fx-p">{result.split.train} will be used for training and {result.split.eval} kept aside to check the model. About {fmtTokens(result.approx_tokens)} tokens in total.</p>}
      {!blocked && result.split.eval === 0 && <Callout tone="warn">No examples are kept aside, so there will be no held-out curve. Add more examples (about 10 or more) or choose a larger share.</Callout>}
      {blocked && <p className="fx-p">You need at least 2 valid examples: one to train on and one to check against.</p>}
      {result.errors?.length > 0 && (
        <>
          <p className="fx-small">{result.valid >= 2 ? 'These rows will be skipped. Fix them and check again if you want them included.' : 'Fix these rows and check again:'}</p>
          <ul className="fx-errors">
            {result.errors.slice(0, 50).map((e, i) => <li key={i}><b>Line {e.line}</b><span>{e.error}</span></li>)}
            {result.errors.length > 50 && <li><b /><span>…and {result.errors.length - 50} more</span></li>}
          </ul>
        </>
      )}
    </div>
  )
}

function HeldOut({ pct, onPick }) {
  return (
    <div className="fx-field">
      <span className="fx-label" id="fx-heldout">Keep some aside for checking</span>
      <div className="fx-seg" role="group" aria-labelledby="fx-heldout">
        {[0, 10, 20, 30].map((p) => (
          <button key={p} type="button" aria-pressed={pct === p} onClick={() => onPick(p)}>{p === 0 ? 'None' : `${p}%`}</button>
        ))}
      </div>
      <p className="fx-help">
        {pct === 0
          ? 'Without held-out examples there is no way to tell real learning from memorising. Use “None” only for tiny tests.'
          : 'These examples are never trained on. The held-out curve shows whether the model really learned, not just memorised (at most 50 rows).'}
      </p>
    </div>
  )
}

function DataStep({ api, state, draft, patch, refresh, go, onCheck }) {
  const datasets = state.datasets || []
  const chosen = datasets.find((d) => d.id === draft.datasetId)
  const [tab, setTab] = useState(datasets.length ? 'saved' : 'starter')
  const [text, setText] = useState('')
  const [name, setName] = useState('')
  const [result, setResult] = useState(null)
  const [over, setOver] = useState(false)
  const act = useAsync()
  const fileRef = useRef(null)
  const fraction = draft.evalPct / 100

  // Re-check when the held-out share changes.
  useEffect(() => { if (text && result) validate(text) }, [draft.evalPct]) // eslint-disable-line react-hooks/exhaustive-deps

  async function validate(t) {
    setResult(null)
    const out = await act.run(() => api.validate({ text: t, eval_fraction: fraction }))
    if (out) setResult(out)
  }
  async function readFile(file) {
    if (!file) return
    if (file.size > MAX_FILE) { act.setError('That file is larger than 8 MB. Split it or keep the best examples.'); return }
    const t = await file.text()
    setText(t); setName(file.name.replace(/\.(jsonl|json|txt)$/i, ''))
    validate(t)
  }
  async function save(body) {
    const ds = await act.run(() => api.createDataset({ ...body, eval_fraction: fraction }))
    if (ds) {
      window.mobius?.signal?.('item_created', { type: 'dataset' })
      await refresh()
      patch({ datasetId: ds.id })
      setText(''); setResult(null)
    }
  }

  if (chosen) {
    return (
      <>
        <h2 className="fx-q">Your training examples</h2>
        <DatasetCard ds={chosen} onChange={() => patch({ datasetId: null })} />
        <DataCheck api={api} datasetId={chosen.id} maxSeqLen={draft.params.max_seq_len} onResult={onCheck}
          onVersion={async (id) => { await refresh(); patch({ datasetId: id }) }}
          onSetting={(p) => patch({ params: { ...draft.params, ...p } })} />
      </>
    )
  }

  return (
    <>
      <div className="fx-section">
        <h2 className="fx-q">What should the model learn?</h2>
        <p className="fx-p">Show it examples: a question and the exact answer you want back. 30–300 good examples are enough to change tone or format.</p>
      </div>

      <div className="fx-seg" role="tablist" aria-label="Where the examples come from">
        {datasets.length > 0 && <button type="button" role="tab" aria-selected={tab === 'saved'} onClick={() => setTab('saved')}><Stack width={16} height={16} aria-hidden="true" />Saved</button>}
        <button type="button" role="tab" aria-selected={tab === 'starter'} onClick={() => setTab('starter')}><Sparkles width={16} height={16} aria-hidden="true" />Starter</button>
        <button type="button" role="tab" aria-selected={tab === 'file'} onClick={() => setTab('file')}><FileUpload width={16} height={16} aria-hidden="true" />File</button>
        <button type="button" role="tab" aria-selected={tab === 'paste'} onClick={() => setTab('paste')}><PastedText width={16} height={16} aria-hidden="true" />Paste</button>
      </div>

      <button type="button" className="fx-linkbtn is-left" onClick={() => go({ name: 'usecase' })}>
        <Globe width={15} height={15} aria-hidden="true" />No examples yet? Build them from a website or documents
      </button>

      {tab === 'saved' && (
        <div className="fx-picks" role="radiogroup" aria-label="Saved datasets">
          {datasets.map((d) => (
            <button key={d.id} type="button" role="radio" aria-checked="false" className="fx-pick" onClick={() => patch({ datasetId: d.id })}>
              <span className="fx-pick-radio" aria-hidden="true" />
              <span className="fx-pick-main">
                <span className="fx-pick-title">{d.name}</span>
                <span className="fx-small">{d.counts.train} to train · {d.counts.eval} held out · {fmtAgo(d.created_at)}</span>
                <CheckLine check={d.check} />
              </span>
            </button>
          ))}
        </div>
      )}

      {tab === 'starter' && (
        <div className="fx-panel">
          <div className="fx-h3">Starter set: “In short” answers</div>
          <p className="fx-p">32 everyday questions, each answered in one sentence that begins with “In short:”. After training, the model answers in that style, so it’s easy to see that training worked. Good for a first, free try.</p>
          <HeldOut pct={draft.evalPct} onPick={(p) => patch({ evalPct: p })} />
          <button type="button" className="fx-btn fx-btn-primary" disabled={act.busy} onClick={() => save({ starter: true })}>
            {act.busy ? <Spinner label="Saving…" /> : 'Use the starter set'}
          </button>
        </div>
      )}

      {tab === 'file' && (
        <>
          <label className={`fx-drop${over ? ' is-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); readFile(e.dataTransfer.files?.[0]) }}>
            <FileUpload width={26} height={26} aria-hidden="true" />
            <strong>{name ? `${name} loaded` : 'Choose a JSONL file'}</strong>
            <span>One example per line, up to 8 MB. Drop it here or tap to choose.</span>
            <input ref={fileRef} type="file" accept=".jsonl,.json,.txt,application/x-ndjson,application/json,text/plain"
              onChange={(e) => { readFile(e.target.files?.[0]); e.target.value = '' }} />
          </label>
          <details className="fx-raw"><summary>What a line looks like</summary><pre className="fx-example">{FORMAT_EXAMPLE}</pre></details>
        </>
      )}

      {tab === 'paste' && (
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-paste">Paste JSONL (one example per line)</label>
          <textarea id="fx-paste" className="fx-textarea" value={text} spellCheck={false} placeholder={FORMAT_EXAMPLE}
            onChange={(e) => { setText(e.target.value); setResult(null) }} />
          <button type="button" className="fx-btn fx-btn-primary" disabled={!text.trim() || act.busy} onClick={() => validate(text)}>
            {act.busy && !result ? <Spinner label="Checking…" /> : 'Check these rows'}
          </button>
        </div>
      )}

      {act.error && <Problem text={act.error} title="That didn’t work" />}

      {(tab === 'file' || tab === 'paste') && result && (
        <>
          <Validation result={result} />
          {result.valid >= 2 && <HeldOut pct={draft.evalPct} onPick={(p) => patch({ evalPct: p })} />}
          {result.valid >= 2 && (
            <div className="fx-field">
              <label className="fx-label" htmlFor="fx-dsname">Name for this dataset</label>
              <input id="fx-dsname" className="fx-input" value={name} maxLength={80} placeholder="e.g. Support answers" onChange={(e) => setName(e.target.value)} />
              <button type="button" className="fx-btn fx-btn-primary" disabled={act.busy}
                onClick={() => save({ text, name: name.trim() || 'My examples', source: tab === 'file' ? 'uploaded file' : 'pasted' })}>
                {act.busy ? <Spinner label="Saving…" /> : `Use these ${result.valid} examples`}
              </button>
            </div>
          )}
        </>
      )}

    </>
  )
}

// ---------------------------------------------------------------- model

function ModelStep({ state, draft, patch, conn, connect, checking, go }) {
  const models = state.catalog?.models || []
  const busyBy = useMemo(() => {
    const m = new Map()
    for (const r of state.runs || []) if (ACTIVE_RUN.has(r.status) && r.free) m.set(r.base_model, r.label)
    return m
  }, [state.runs])

  if (!conn.ready) {
    return (
      <>
        <h2 className="fx-q">Pick a base model</h2>
        <Callout tone="warn" title="Connect Fireworks first"
          action={<button type="button" className="fx-btn fx-btn-primary" onClick={() => go({ name: 'connect' })}>Open Connection</button>}>
          The list of trainable models comes live from your Fireworks account.
        </Callout>
      </>
    )
  }
  if (!models.length) {
    return (
      <>
        <h2 className="fx-q">Pick a base model</h2>
        <div className="fx-empty">
          <strong>No model list yet</strong>
          <span>Ask Fireworks which models your account can fine-tune.</span>
          <button type="button" className="fx-btn fx-btn-primary" disabled={checking} onClick={() => connect({ refreshModels: true })}>
            {checking ? <Spinner label="Asking Fireworks…" /> : 'Load models'}
          </button>
        </div>
      </>
    )
  }
  return (
    <>
      <div className="fx-section">
        <h2 className="fx-q">Pick a base model</h2>
        <p className="fx-p">This is the model you teach. Only models marked “Usable in Möbius” can go into your model picker afterwards.</p>
      </div>
      <div className="fx-picks" role="radiogroup" aria-label="Base model">
        {models.map((m) => {
          const busy = busyBy.get(m.id)
          const unpriced = !m.free && m.train_price == null
          const disabled = !!busy || unpriced
          const picked = draft.model === m.id
          return (
            <button key={m.id} type="button" role="radio" aria-checked={picked} className="fx-pick" disabled={disabled}
              onClick={() => patch({ model: m.id })}>
              <span className="fx-pick-radio" aria-hidden="true">{picked && <Check width={14} height={14} />}</span>
              <span className="fx-pick-main">
                <span className="fx-pick-title">{m.name}</span>
                <span className="fx-badges">
                  {m.free && m.servable_after_tuning && <span className="fx-badge is-star">Recommended</span>}
                  {m.free ? <span className="fx-badge is-ok">Free to train</span>
                    : unpriced ? <span className="fx-badge is-warn">No price on record</span>
                      : <span className="fx-badge">${m.train_price} per 1M tokens</span>}
                  {m.servable_after_tuning ? <span className="fx-badge is-ok">Usable in Möbius after training</span> : <span className="fx-badge">Training only</span>}
                </span>
                {busy && <span className="fx-small">Busy: “{busy}” is using the free slot for this model. Wait for it, or stop it.</span>}
                {unpriced && <span className="fx-small">Fireworks Lab won’t start a paid run without a known price.</span>}
                {!busy && !unpriced && m.training_context > 0 && <span className="fx-small">Trains on examples up to {fmtTokens(m.training_context)} tokens long.</span>}
              </span>
            </button>
          )
        })}
      </div>
      <p className="fx-small">Model list from Fireworks, updated {fmtAgo(state.catalog.fetched_at)}. Prices as of {state.catalog.prices_as_of}.</p>
    </>
  )
}

// ---------------------------------------------------------------- settings

export function Stepper({ id, value, min, max, step = 1, onChange }) {
  const n = Number(value)
  return (
    <div className="fx-stepper">
      <button type="button" aria-label="Less" disabled={!(n > min)} onClick={() => onChange(Math.max(min, n - step))}>−</button>
      <input id={id} inputMode="numeric" value={value} onChange={(e) => onChange(e.target.value.replace(/[^0-9]/g, ''))} />
      <button type="button" aria-label="More" disabled={!(n < max)} onClick={() => onChange(Math.min(max, n + step))}>+</button>
    </div>
  )
}

export function paramErrors(params, limits, model) {
  const errs = {}
  for (const [k, [lo, hi]] of Object.entries(limits || {})) {
    const v = Number(params[k])
    if (params[k] === '' || !Number.isFinite(v)) errs[k] = 'Enter a number.'
    else if (v < lo || v > hi) errs[k] = `Between ${lo} and ${hi}.`
  }
  if (model?.servable_after_tuning && Number(params.lora_rank) > 64) errs.lora_rank = 'Use 64 or lower so the tuned model can be used in Möbius.'
  if (model?.training_context && Number(params.max_seq_len) > model.training_context) errs.max_seq_len = `${model.name} trains on at most ${model.training_context} tokens per example.`
  return errs
}

function Param({ id, label, help, error, children }) {
  return (
    <div className="fx-param">
      <label className="fx-label" htmlFor={id}>{label}</label>
      <div className="fx-param-ctl">{children}</div>
      <p className="fx-help">{help}</p>
      {error && <p className="fx-err" role="alert">{error}</p>}
    </div>
  )
}

function SettingsStep({ state, draft, patch, model, dataset }) {
  const p = draft.params
  const set = (k, v) => patch({ params: { ...p, [k]: v } })
  const errs = paramErrors(p, state.limits, model)
  const nTrain = dataset?.counts?.train || 0
  const perEpoch = Math.max(1, Math.ceil(nTrain / Math.max(1, Number(p.batch_size) || 1)))
  const total = perEpoch * (Number(p.epochs) || 0)
  const checks = dataset?.counts?.eval ? Math.floor(Math.max(0, total - 1) / Math.max(1, Number(p.eval_every) || 1)) + 2 : 0
  const ranks = RANKS.filter((r) => !model?.servable_after_tuning || r <= 64)
  const lengths = LENGTHS.filter((l) => !model?.training_context || l <= model.training_context)
  const defaults = state.defaults || {}
  const isDefault = Object.keys(defaults).every((k) => String(defaults[k]) === String(p[k]))

  return (
    <>
      <div className="fx-section">
        <h2 className="fx-q">How hard should it study?</h2>
        <p className="fx-p">The recommended settings suit most small datasets. Change them only if a run under- or over-learns.</p>
      </div>
      <Callout tone="info" title={`${total} training step${total === 1 ? '' : 's'}`}
        action={!isDefault && <button type="button" className="fx-btn fx-btn-secondary" onClick={() => patch({ params: { ...defaults } })}>Use recommended</button>}>
        {perEpoch} per pass over your {nTrain} examples{checks ? ` · checks the held-out set ${checks} times` : ''}.
      </Callout>
      <div className="fx-params">
        <Param id="fx-epochs" label="Passes over the data (epochs)" error={errs.epochs}
          help="How many times the model reads every example. More passes learn the style more firmly; too many start to memorise.">
          <Stepper id="fx-epochs" value={p.epochs} min={1} max={state.limits?.epochs?.[1] || 20} onChange={(v) => set('epochs', v === '' ? '' : Number(v))} />
        </Param>
        <Param id="fx-lr" label="Learning speed" error={errs.learning_rate}
          help={`How big each correction is (now ${Number(p.learning_rate).toExponential(0)}). Standard works for most data; go gentler if the held-out curve jumps around.`}>
          <select id="fx-lr" className="fx-select" value={String(p.learning_rate)} onChange={(e) => set('learning_rate', Number(e.target.value))}>
            {!LRS.some((l) => l.v === Number(p.learning_rate)) && <option value={String(p.learning_rate)}>{Number(p.learning_rate).toExponential(0)}</option>}
            {LRS.map((l) => <option key={l.v} value={String(l.v)}>{l.label}</option>)}
          </select>
        </Param>
      </div>
      <details className="fx-panel" style={{ gap: 0 }}>
        <summary className="fx-label" style={{ cursor: 'pointer', minHeight: 28 }}>Advanced</summary>
        <div className="fx-params" style={{ marginTop: 8, background: 'transparent' }}>
          <Param id="fx-rank" label="Add-on size (LoRA rank)" error={errs.lora_rank}
            help={model?.servable_after_tuning ? 'How much new behaviour the add-on can hold. 16 is plenty for style and format; 64 is the most Möbius can use.' : 'How much new behaviour the add-on can hold. 16 is plenty for style and format.'}>
            <select id="fx-rank" className="fx-select" value={String(p.lora_rank)} onChange={(e) => set('lora_rank', Number(e.target.value))}>
              {!ranks.includes(Number(p.lora_rank)) && <option value={String(p.lora_rank)}>{p.lora_rank}</option>}
              {ranks.map((r) => <option key={r} value={String(r)}>{r}</option>)}
            </select>
          </Param>
          <Param id="fx-batch" label="Examples per step (batch size)" error={errs.batch_size}
            help="How many examples each correction looks at. Larger batches are steadier but take fewer steps.">
            <Stepper id="fx-batch" value={p.batch_size} min={1} max={state.limits?.batch_size?.[1] || 128} onChange={(v) => set('batch_size', v === '' ? '' : Number(v))} />
          </Param>
          <Param id="fx-len" label="Longest example (tokens)" error={errs.max_seq_len}
            help="Examples longer than this are skipped. Raise it only if your examples are long.">
            <select id="fx-len" className="fx-select" value={String(p.max_seq_len)} onChange={(e) => set('max_seq_len', Number(e.target.value))}>
              {!lengths.includes(Number(p.max_seq_len)) && <option value={String(p.max_seq_len)}>{p.max_seq_len}</option>}
              {lengths.map((l) => <option key={l} value={String(l)}>{l.toLocaleString()}</option>)}
            </select>
          </Param>
          <Param id="fx-every" label="Check held-out every N steps" error={errs.eval_every}
            help="Also checked at the very start and the end. More often gives a smoother held-out curve but costs a little more on paid models.">
            <Stepper id="fx-every" value={p.eval_every} min={1} max={Math.max(1, Math.min(state.limits?.eval_every?.[1] || 1000, total || 1))} onChange={(v) => set('eval_every', v === '' ? '' : Number(v))} />
          </Param>
          <Param id="fx-ckpt" label="Save a checkpoint every N steps" error={errs.checkpoint_every}
            help="Saved versions you can pick from and publish later. 0 saves only the final model.">
            <Stepper id="fx-ckpt" value={p.checkpoint_every ?? 0} min={0} max={Math.max(1, total || 1)} onChange={(v) => set('checkpoint_every', v === '' ? '' : Number(v))} />
          </Param>
          <Param id="fx-auto" label="Stop automatically when it stops improving"
            help="Stops once the held-out check hasn’t improved for three checks in a row, and keeps the best version saved. Needs held-out examples.">
            <div className="fx-seg" role="group" aria-label="Stop automatically when it stops improving" id="fx-auto">
              <button type="button" aria-pressed={p.auto_stop !== false} onClick={() => set('auto_stop', true)}>On</button>
              <button type="button" aria-pressed={p.auto_stop === false} onClick={() => set('auto_stop', false)}>Off</button>
            </div>
          </Param>
          <Param id="fx-sched" label="Slow down towards the end" help="Linear lowers the learning speed step by step to zero, which usually ends cleaner. Constant keeps it the same.">
            <div className="fx-seg" role="group" aria-label="Learning speed schedule">
              <button type="button" aria-pressed={p.schedule === 'linear'} onClick={() => set('schedule', 'linear')}>Linear</button>
              <button type="button" aria-pressed={p.schedule === 'constant'} onClick={() => set('schedule', 'constant')}>Constant</button>
            </div>
          </Param>
        </div>
      </details>
    </>
  )
}

// ---------------------------------------------------------------- review

function ReviewStep({ api, draft, patch, conn, go, onStarted, onBack }) {
  const [est, setEst] = useState(null)
  const est$ = useAsync()
  const start = useAsync()
  const [limit, setLimit] = useState('')
  const [agree, setAgree] = useState(false)

  useEffect(() => {
    let live = true
    est$.run(async () => {
      const out = await api.estimate({ dataset_id: draft.datasetId, base_model: draft.model, params: draft.params })
      if (!live) return
      setEst(out)
      if (!out.free && out.cost_usd != null) setLimit(String(Math.max(0.5, Math.ceil(out.cost_usd * 150) / 100).toFixed(2)))
    })
    return () => { live = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const paid = est && !est.free
  const limitNum = Number(limit)
  const limitOk = !paid || (Number.isFinite(limitNum) && limitNum >= (est.cost_usd || 0))
  const canStart = conn.ready && est && !est.warning && limitOk && (!paid || agree) && !start.busy
  const steps = est?.total_steps || 0
  const lo = Math.round(2 + steps * 0.25)
  const hi = Math.round(3 + steps * 1)

  async function go_() {
    const body = { dataset_id: draft.datasetId, base_model: draft.model, params: draft.params, label: draft.label.trim() || undefined }
    if (paid) body.confirm_paid = { approved: true, max_cost_usd: limitNum, owner_message: 'Confirmed on the Fireworks Lab screen' }
    const run = await start.run(() => api.startRun(body))
    if (run) {
      window.mobius?.signal?.('item_created', { type: 'run' })
      onStarted(run)
    }
  }

  return (
    <>
      <div className="fx-section">
        <h2 className="fx-q">Ready to train</h2>
        <p className="fx-p">Check this once. Nothing is trained or billed until you tap Start.</p>
      </div>
      {est$.busy && !est && <div className="fx-panel"><Spinner label="Working out steps and cost…" /></div>}
      {est$.error && <Problem text={est$.error} title="This plan can’t start" />}
      {est && (
        <>
          <section className="fx-panel">
            <div className="fx-cost">
              <strong>{est.free ? 'Free' : fmtUsd(est.cost_usd)}</strong>
              <span className="fx-small">{est.free ? 'Free tier: training costs nothing.' : `${est.tokens_exact ? '' : 'About '}${fmtTokens(est.tokens_trained + est.tokens_evaluated)} tokens at $${est.price_per_million} per 1M, billed to your Fireworks account.`}</span>
            </div>
            {est.warning && <Callout tone="bad">{est.warning}</Callout>}
            <Kv rows={[
              ['Examples', `${est.dataset.counts.train} to train · ${est.dataset.counts.eval} held out`],
              ['Base model', est.model_name],
              ['After training', est.servable_after_tuning ? 'Can be added to your model picker' : 'Training only (not usable in Möbius)'],
              ['Steps', `${est.total_steps} (${est.steps_per_epoch} per pass × ${est.params.epochs})`],
              ['Settings', `speed ${Number(est.params.learning_rate).toExponential(0)} ${est.params.schedule}, rank ${est.params.lora_rank}, batch ${est.params.batch_size}`],
              ['Rough time', `${lo}–${hi} min`],
            ]} />
            <p className="fx-small">Token counts are estimates until the run prepares the data with the model’s own tokenizer. The first step warms up for a couple of minutes.</p>
          </section>
          <div className="fx-field">
            <label className="fx-label" htmlFor="fx-label">Name this run</label>
            <input id="fx-label" className="fx-input" maxLength={80} value={draft.label} placeholder={`${est.model_name} on ${est.dataset.name}`}
              onChange={(e) => patch({ label: e.target.value })} />
          </div>
          {paid && (
            <section className="fx-panel">
              <div className="fx-field">
                <label className="fx-label" htmlFor="fx-limit">Spending limit for this run (USD)</label>
                <input id="fx-limit" className={`fx-input${limitOk ? '' : ' is-bad'}`} inputMode="decimal" value={limit} onChange={(e) => setLimit(e.target.value.replace(/[^0-9.]/g, ''))} />
                {!limitOk && <p className="fx-err">Set at least {fmtUsd(est.cost_usd)}, the estimate.</p>}
              </div>
              <label className="fx-check">
                <input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} />
                <span>I understand this bills my Fireworks account about {fmtUsd(est.cost_usd)}.</span>
              </label>
            </section>
          )}
        </>
      )}
      {!conn.ready && (
        <Callout tone="warn" title="Connect Fireworks to start" action={<button type="button" className="fx-btn fx-btn-primary" onClick={() => go({ name: 'connect' })}>Open Connection</button>} />
      )}
      {start.error && <Problem text={start.error} title="The run didn’t start" onConnect={() => go({ name: 'connect' })} />}
      <div className="fx-foot">
        <button type="button" className="fx-btn fx-btn-secondary" onClick={onBack}>Back</button>
        <button type="button" className="fx-btn fx-btn-strong" disabled={!canStart} onClick={go_}>
          {start.busy ? <Spinner label="Starting…" /> : 'Start training'}
        </button>
      </div>
    </>
  )
}

// ---------------------------------------------------------------- wizard shell

export default function Wizard({ api, state, refresh, conn, connect, checking, go, home, preset }) {
  const fresh = { step: 0, datasetId: null, model: null, params: { ...(state.defaults || {}) }, evalPct: 10, label: '' }
  const [draft, setDraft] = useState(fresh)
  const [loaded, setLoaded] = useState(false)
  const [dataCheck, setDataCheck] = useState(null)   // the data step's live check (with the draft's longest-example setting)

  useEffect(() => {
    let live = true
    Promise.resolve(window.mobius?.storage?.get(DRAFT)).then((d) => {
      if (live && d && typeof d === 'object') setDraft({ ...fresh, ...d, params: { ...fresh.params, ...(d.params || {}) } })
    }).catch(() => {}).finally(() => {
      if (!live) return
      if (preset?.datasetId) setDraft((x) => ({ ...x, datasetId: preset.datasetId, step: 1 }))
      setLoaded(true)
    })
    return () => { live = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (loaded) window.mobius?.storage?.set(DRAFT, draft)?.catch?.(() => {}) }, [draft, loaded])

  const patch = (p) => setDraft((d) => ({ ...d, ...p }))
  const dataset = (state.datasets || []).find((d) => d.id === draft.datasetId)
  const model = (state.catalog?.models || []).find((m) => m.id === draft.model)
  const errs = paramErrors(draft.params, state.limits, model)

  // Drop selections that no longer exist (deleted dataset, model gone from the catalog).
  useEffect(() => {
    if (!loaded) return
    if (draft.datasetId && !dataset) patch({ datasetId: null, step: 0 })
  }, [loaded, dataset]) // eslint-disable-line react-hooks/exhaustive-deps

  const blocked = dataset && (dataCheck?.dataset_id === dataset.id ? dataCheck.blocking : dataset.check?.blocking)
  const can = [
    !!dataset && !blocked,
    !!model,
    Object.keys(errs).length === 0,
    true,
  ]
  const step = Math.min(draft.step, can.findIndex((c) => !c) === -1 ? 3 : can.findIndex((c) => !c))
  const why = [blocked ? 'Fix the data check’s “must fix” problems first.' : 'Choose or add your examples first.', 'Pick a base model to continue.', 'Fix the highlighted setting to continue.'][step]

  function back() { if (step === 0) home(); else patch({ step: step - 1 }) }
  function next() { if (can[step]) { patch({ step: step + 1 }); window.scrollTo?.(0, 0) } }
  function started(run) {
    window.mobius?.storage?.remove?.(DRAFT)?.catch?.(() => {})
    refresh()
    go({ name: 'run', id: run.id })
  }

  if (!loaded) return <div className="fx-page"><TopBar title="New fine-tune" onBack={home} /><Spinner label="Loading…" /></div>

  let content
  if (step === 0) content = <DataStep api={api} state={state} draft={draft} patch={patch} refresh={refresh} go={go} onCheck={setDataCheck} />
  else if (step === 1) content = <ModelStep state={state} draft={draft} patch={patch} conn={conn} connect={connect} checking={checking} go={go} />
  else if (step === 2) content = <SettingsStep state={state} draft={draft} patch={patch} model={model} dataset={dataset} />
  else content = <ReviewStep key={`${draft.datasetId}|${draft.model}|${JSON.stringify(draft.params)}`} api={api} draft={draft} patch={patch} conn={conn} go={go} onStarted={started} onBack={back} />

  return (
    <div className="fx-page">
      <TopBar title="New fine-tune" sub={[dataset?.name, model?.name].filter(Boolean).join(' · ') || 'Step by step'} onBack={home}
        right={(draft.datasetId || draft.model) && <button type="button" className="fx-btn fx-btn-ghost" style={{ fontSize: 14 }} onClick={() => setDraft({ ...fresh })}>Start over</button>} />
      <ol className="fx-steps" aria-label="Steps">
        {STEPS.map((s, i) => (
          <li key={s} className={i < step ? 'is-done' : i === step ? 'is-now' : ''} aria-current={i === step ? 'step' : undefined}><span>{i + 1}. {s}</span></li>
        ))}
      </ol>
      {content}
      {step < 3 && !can[step] && <p className="fx-small" style={{ textAlign: 'center', margin: '0 0 -8px' }} aria-live="polite">{why}</p>}
      {step < 3 && (
        <div className="fx-foot">
          <button type="button" className="fx-btn fx-btn-secondary" onClick={back}>Back</button>
          <button type="button" className="fx-btn fx-btn-strong" disabled={!can[step]} onClick={next}>Next</button>
        </div>
      )}
    </div>
  )
}
