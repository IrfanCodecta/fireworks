import { useCallback, useEffect, useRef, useState } from 'react'
import { Check, ChevronRight, Edit, ExternalLink, Play, Stop } from '@openai/apps-sdk-ui/components/Icon'
import { ACTIVE_PUB, ACTIVE_RUN, BILLING_URL, advise } from './api.js'
import { LossChart } from './charts.jsx'
import {
  Callout, Kv, Problem, RUN_STATUS, Sheet, Spinner, StatusChip, TopBar, Who,
  fmtDuration, fmtLoss, fmtLr, fmtTokens, fmtUsd, fmtWhen, shortModel, useAsync,
} from './common.jsx'
import { describeAudit } from './Audit.jsx'
import { ScorePanel } from './Evals.jsx'
import { runLine } from './Home.jsx'
import PlanPage from './PlanPage.jsx'

function usePoll(fn, ms, on) {
  useEffect(() => {
    if (!on) return undefined
    let timer = null
    const stop = window.mobius?.onVisibilityChange?.((v) => {
      clearInterval(timer)
      if (v) timer = setInterval(fn, ms)
    })
    if (!stop) timer = setInterval(fn, ms)
    return () => { clearInterval(timer); stop?.() }
  }, [fn, ms, on])
}

const MODEL_ID = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/
function slugify(text) {
  return (String(text || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40).replace(/-+$/, '')) || 'model'
}

// ---------------------------------------------------------------- status

function StatusBlock({ run, go }) {
  const active = ACTIVE_RUN.has(run.status)
  const p = run.progress || {}
  const pct = p.total_steps ? Math.min(100, Math.round(((p.step || 0) / p.total_steps) * 100)) : 0
  const indeterminate = !['training', 'stopping'].includes(run.status) || (run.status === 'training' && !(run.metrics || []).length)
  const tip = advise(run.waiting)
  let line = runLine(run)
  if (run.status === 'completed') line = `Finished after ${p.step} steps${run.last_eval_loss != null ? ` · held-out loss ${fmtLoss(run.last_eval_loss)}` : ''}`
  if (run.status === 'stopped') line = `Stopped at step ${p.step}${run.checkpoint?.name ? '; what was trained is saved' : ''}`
  if (run.status === 'failed') line = 'Stopped with an error'
  return (
    <section className="fx-statusline" aria-live="polite">
      <div className="fx-between">
        <StatusChip map={RUN_STATUS} status={run.status} waiting={!!run.waiting} />
        <span className="fx-small">{run.free ? 'Free tier' : `${fmtUsd((run.progress || {}).cost_usd)} so far`}</span>
      </div>
      {!run.waiting && <p className="fx-statusline-text">{line}</p>}
      {active && (
        <div className={`fx-bar is-big${indeterminate ? ' is-indeterminate' : ''}`} role="progressbar" aria-label="Training progress"
          aria-valuenow={indeterminate ? undefined : pct} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${pct}%` }} /></div>
      )}
      {run.waiting && (
        <Callout tone="warn" title={tip?.title || 'Paused for a moment'}
          action={tip?.action === 'connect' && <button type="button" className="fx-btn fx-btn-primary" onClick={() => go({ name: 'settings' })}>Open settings</button>}>
          {run.waiting} It continues by itself.
        </Callout>
      )}
      {run.status === 'failed' && <Problem text={run.error} title="Training stopped with an error" onConnect={() => go({ name: 'settings' })} />}
      {run.stop_requested && active && <Callout tone="info">Stopping: the step in flight finishes, then what was trained is saved.</Callout>}
    </section>
  )
}

// ---------------------------------------------------------------- publish

function PubSteps({ pub }) {
  const order = ['queued', 'promoting', 'loading', 'deploying', 'published']
  const created = order.indexOf(pub.status) >= 2
  const loaded = pub.status === 'published'
  const picker = pub.picker?.state
  const items = [
    ['Create the model on Fireworks', created, !created],
    ['Load it so it can answer', loaded, created && !loaded],
    ['Add it to your Möbius model picker', picker === 'registered', loaded && picker !== 'registered'],
  ]
  return (
    <ol className="fx-pubsteps">
      {items.map(([label, done, now]) => (
        <li key={label} className={done ? 'is-done' : now ? 'is-now' : ''}>
          <i aria-hidden="true">{done ? <Check width={13} height={13} /> : null}</i>
          <span className="fx-grow">{label}</span>
          {now && !done && !(loaded && picker === 'waiting_restart') && <Spinner />}
        </li>
      ))}
    </ol>
  )
}

function PublishSheet({ api, run, checkpoint, onClose, onDone }) {
  const [label, setLabel] = useState(`${run.label} (tuned)`.slice(0, 100))
  const pickedOlder = checkpoint && checkpoint.step !== run.checkpoint?.step
  const [modelId, setModelId] = useState(`${slugify(run.label)}-${pickedOlder ? `s${checkpoint.step}-` : ''}${run.id.slice(-4)}`)
  const act = useAsync()
  const idOk = MODEL_ID.test(modelId)
  async function publish() {
    const out = await act.run(() => api.publish({ run_id: run.id, label: label.trim() || undefined, model_id: modelId, step: pickedOlder ? checkpoint.step : undefined }))
    if (out) { window.mobius?.signal?.('item_created', { type: 'publish' }); onDone() }
  }
  return (
    <Sheet open={!!checkpoint} title="Publish to your model picker" onClose={onClose}
      actions={(close) => <>
        <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Cancel</button>
        <button type="button" className="fx-btn fx-btn-strong" onClick={publish} disabled={act.busy || !idOk || !label.trim()}>{act.busy ? 'Publishing…' : 'Publish'}</button>
      </>}>
      <p className="fx-p">
        {pickedOlder ? `Publishes the version saved at step ${checkpoint?.step}. ` : ''}
        Fireworks loads it (no standing fee, billed per token when it answers) and it appears in every chat’s model menu. Takes 1–3 minutes.
      </p>
      <div className="fx-field">
        <label className="fx-label" htmlFor="fx-pub-label">Name in the model picker</label>
        <input id="fx-pub-label" className="fx-input" maxLength={100} value={label} onChange={(e) => setLabel(e.target.value)} />
      </div>
      <details className="fx-raw">
        <summary>Fireworks model id</summary>
        <div className="fx-field" style={{ marginTop: 8 }}>
          <input className={`fx-input fx-mono${idOk ? '' : ' is-bad'}`} value={modelId} maxLength={63} aria-label="Fireworks model id"
            onChange={(e) => setModelId(e.target.value.toLowerCase())} />
          {!idOk && <p className="fx-err">Lowercase letters, digits and hyphens; start and end with a letter or digit.</p>}
        </div>
      </details>
      {act.error && <Problem text={act.error} title="Publishing didn’t start" />}
    </Sheet>
  )
}

function PublishedPanel({ api, pub, reload }) {
  const [confirm, setConfirm] = useState(false)
  const act = useAsync()
  const live = pub.status === 'published'
  const picker = pub.picker?.state
  async function unpublish() {
    const out = await act.run(() => api.unpublish(pub.id))
    if (out) { setConfirm(false); window.mobius?.signal?.('item_deleted'); reload() }
  }
  return (
    <section className="fx-panel" aria-labelledby="fx-pub-h">
      <div className="fx-between">
        <h2 className="fx-h3" id="fx-pub-h">{live ? (picker === 'registered' ? 'In your model picker' : 'Published') : pub.status === 'unpublishing' ? 'Unpublishing…' : 'Publishing…'}</h2>
        {live && <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" onClick={() => { act.setError(''); setConfirm(true) }}>Unpublish</button>}
      </div>
      {live ? (
        <p className="fx-p">Pick “{pub.label}” in any chat’s model menu{pub.step != null ? ` (the version from step ${pub.step})` : ''}. Billed per token by Fireworks when it answers.</p>
      ) : pub.status !== 'unpublishing' && <PubSteps pub={pub} />}
      {live && picker === 'waiting_restart' && <Callout tone="warn">Works by id now; it appears in the picker after Möbius restarts.</Callout>}
      {live && picker === 'error' && <Problem text={pub.picker?.message} title="The model picker didn’t accept it" />}
      {pub.waiting && <Callout tone="warn">{advise(pub.waiting)?.body || pub.waiting}</Callout>}
      <Sheet open={confirm} title="Unpublish this model?" onClose={() => setConfirm(false)}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Keep it</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" onClick={unpublish} disabled={act.busy}>{act.busy ? 'Unpublishing…' : 'Unpublish'}</button>
        </>}>
        <p className="fx-p">“{pub.label}” leaves your model picker and stops answering. It stays saved in your Fireworks account, so you can publish it again later.</p>
        {act.error && <p className="fx-err" role="alert">{act.error}</p>}
      </Sheet>
    </section>
  )
}

// ---------------------------------------------------------------- checkpoints

function Checkpoints({ run, current, onPublish }) {
  const list = run.checkpoints || []
  if (!list.length) return null
  return (
    <section className="fx-section" aria-labelledby="fx-ck-h">
      <h2 className="fx-h2" id="fx-ck-h">Saved versions</h2>
      <div className="fx-list">
        {[...list].reverse().map((c) => {
          const isLive = current && current.status === 'published' && (current.step ?? run.checkpoint?.step) === c.step
          return (
            <div key={c.name} className="fx-run is-static">
              <div className="fx-run-main">
                <span className="fx-run-title">Step {c.step}{c.step === run.checkpoint?.step ? ' · latest' : ''}</span>
                <span className="fx-run-meta">
                  <span>held-out loss {fmtLoss(c.eval_loss)}{c.eval_step != null && c.eval_step !== c.step ? ` (checked at step ${c.eval_step})` : ''}</span>
                  {c.best && <span className="fx-badge is-ok"><Check width={12} height={12} aria-hidden="true" />Best</span>}
                  {isLive && <span className="fx-badge">Published</span>}
                </span>
              </div>
              {run.servable && !isLive && !current && (
                <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" onClick={() => onPublish(c)}>Publish this one</button>
              )}
            </div>
          )
        })}
      </div>
      {current && run.servable && list.length > 1 && <p className="fx-small">To publish a different version, unpublish the current one first.</p>}
    </section>
  )
}

// ---------------------------------------------------------------- end-of-run report

// The report (runner.write_reports) still has work the page should wait for.
function reportPending(run) {
  const r = run.report
  if (!r) return false
  const published = (run.publishes || []).some((p) => p.status === 'published')
  return r.status === 'preparing' || r.samples?.status === 'writing' || (r.samples?.status === 'after_publish' && published)
    || (published && r.recommended && (!r.score || ['queued', 'generating', 'judging'].includes(r.score.status)))
}

const SCORE_BUSY = new Set(['queued', 'generating', 'judging'])

// The automatic score of the published recommended version (runner.start_auto_score).
function ReportScore({ score, rec, recPublished, go }) {
  if (!rec) return null
  let body
  if (!score) {
    body = <p className="fx-small">{recPublished
      ? 'Scoring starts within a minute of publishing.'
      : `Publishing step ${rec.step} here also scores it: a judge compares it with the base model on up to 8 held-out examples, within your spending cap (Settings).`}</p>
  } else if (score.status === 'not_started') {
    body = <Problem text={score.error} title="Couldn’t start the score" />
  } else if (score.status === 'out_of_credit') {
    body = <Callout tone="bad" title="Couldn’t score: add Fireworks credits"
      action={<a className="fx-btn fx-btn-primary" href={BILLING_URL} target="_blank" rel="noopener noreferrer">Add credits<ExternalLink width={14} height={14} aria-hidden="true" /></a>}>
      Fireworks refused to bill the scoring calls. The report and the published model are unaffected; score it again from the Score panel once you have credits.</Callout>
  } else if (SCORE_BUSY.has(score.status)) {
    body = <button type="button" className="fx-run" onClick={() => go({ name: 'eval', id: score.eval_id })}><div className="fx-run-main"><span className="fx-run-title"><Spinner /> Scoring step {score.step}…</span><span className="fx-run-meta"><span>up to {fmtUsd(score.max_cost_usd)}</span><span>open to watch</span></span></div><ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" /></button>
  } else {
    body = (
      <button type="button" className="fx-run" onClick={() => go({ name: 'eval', id: score.eval_id })}>
        <div className="fx-run-main">
          <span className="fx-run-title">{score.verdict?.line || (score.status === 'capped' ? 'Stopped at your spending cap before finishing.' : score.error || `Scoring ${score.status}.`)}</span>
          <span className="fx-run-meta"><span>step {score.step} vs the base model</span>{score.cost_usd != null && <span>{fmtUsd(score.cost_usd)}</span>}<span>full score</span></span>
        </div>
        <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
      </button>
    )
  }
  return <div className="fx-report-samples"><h3 className="fx-h3">Score</h3>{body}</div>
}

function EndReport({ run, current, canPublish, onPublish, go }) {
  const r = run.report
  if (!r) return null
  if (r.status === 'preparing') {
    return (
      <section className="fx-rv is-wait" aria-live="polite">
        <div className="fx-rv-main">
          <span className="fx-rv-kicker">End-of-run report</span>
          <p className="fx-rv-line"><Spinner /> Writing the report on how this run went…</p>
        </div>
      </section>
    )
  }
  const v = r.verdict || {}
  const rec = r.recommended
  const ck = rec && (run.checkpoints || []).find((c) => c.step === rec.step)
  const publishedStep = current ? (current.step ?? run.checkpoint?.step) : null
  const s = r.samples || {}
  const answered = (s.items || []).some((i) => i.answer != null || i.error)
  const recPublished = !!rec && current?.status === 'published' && publishedStep === rec.step
  let recAction = null
  if (recPublished) recAction = <span className="fx-badge is-ok"><Check width={12} height={12} aria-hidden="true" />Published</span>
  else if (rec && canPublish && ck) recAction = <button type="button" className="fx-btn fx-btn-strong" onClick={() => onPublish(ck)}>Publish &amp; score step {rec.step}</button>
  return (
    <section className="fx-report" aria-labelledby="fx-report-h">
      <div className={`fx-rv is-${v.tone || 'ok'}`}>
        <div className="fx-rv-main">
          <span className="fx-rv-kicker">End-of-run report</span>
          <h2 className="fx-rv-head" id="fx-report-h">{v.headline}</h2>
          <p className="fx-rv-line">{v.line}</p>
          {v.suggestion && <p className="fx-rv-tip">{recPublished && /^Publish /.test(v.suggestion) ? `That is the version you published (step ${rec.step}).` : v.suggestion}</p>}
        </div>
      </div>
      {rec && (
        <div className="fx-report-rec">
          <div className="fx-grow">
            <span className="fx-run-title">Version to publish: step {rec.step}</span>
            <span className="fx-run-meta"><span>held-out loss {fmtLoss(rec.eval_loss)}</span>
              {current && publishedStep !== rec.step && <span>step {publishedStep} is published now; unpublish it to publish this one</span>}</span>
          </div>
          {recAction}
        </div>
      )}
      <ReportScore score={r.score} rec={rec} recPublished={recPublished} go={go} />
      <div className="fx-report-samples">
        <h3 className="fx-h3">Sample answers</h3>
        {s.status === 'none' && <p className="fx-small">This run’s data kept no questions out of training, so there is nothing to ask it.</p>}
        {s.status === 'after_publish' && (
          <p className="fx-small">
            Answers to {(s.items || []).length} held-out questions appear here after you publish {rec ? `step ${rec.step}` : 'a version'}.
            A saved version that isn’t published can’t answer: Fireworks takes over a minute to wake it up, and Möbius stops waiting after 60 seconds.
          </p>
        )}
        {s.status === 'writing' && !answered && <Spinner label="Asking the published version…" />}
        {s.status === 'blocked' && <Problem text={s.blocked} title="Your Fireworks balance is too low for sample answers" />}
        {['ready', 'writing'].includes(s.status) && rec && s.step != null && s.step !== rec.step && (
          <p className="fx-small">These come from the published version (step {s.step}), not step {rec.step}.</p>
        )}
        {['ready', 'writing'].includes(s.status) && (s.items || []).map((i) => (
          <div key={i.row} className="fx-report-sample">
            <div className="fx-bubble is-user">{i.question}</div>
            <div className="fx-compare-cols">
              <div className="fx-answer fx-expected"><small>Expected, from your data</small><p>{i.expected}</p></div>
              <div className={`fx-answer is-tuned${i.answer == null ? ' is-missing' : ''}`}>
                <small>Step {i.step ?? s.step}</small>
                <p>{i.answer != null ? (i.answer || '(an empty answer)') + (i.finish === 'length' ? ` … (cut off at ${s.max_tokens} tokens)` : '')
                  : i.error ? `No answer: ${i.error}` : 'Asking…'}</p>
              </div>
            </div>
          </div>
        ))}
        {['ready', 'writing'].includes(s.status) && <p className="fx-small">Temperature 0, at most {s.max_tokens} tokens each. The untrained model isn’t shown: at this length it only thinks and gives no visible answer.</p>}
      </div>
    </section>
  )
}

// ---------------------------------------------------------------- try it

function TryPanel({ api, run, published, focusRef }) {
  const [mode, setMode] = useState(published ? 'both' : 'base')
  const [prompt, setPrompt] = useState('')
  const [turns, setTurns] = useState([])
  const act = useAsync()
  useEffect(() => { if (!published) setMode('base') }, [published])
  async function ask() {
    const q = prompt.trim()
    if (!q || act.busy) return
    const sides = mode === 'both' ? ['base', 'tuned'] : [mode]
    const out = await act.run(() => api.compare({ run_id: run.id, prompt: q, sides }))
    if (out) { setTurns((t) => [...t, { q, row: out.rows?.[0] || {}, sides }].slice(-6)); setPrompt('') }
  }
  return (
    <section className="fx-panel" aria-labelledby="fx-try-h">
      <div className="fx-between fx-wrap">
        <h2 className="fx-h3" id="fx-try-h">Try it</h2>
        <div className="fx-seg is-small" role="group" aria-label="Which model answers">
          <button type="button" aria-pressed={mode === 'both'} disabled={!published} onClick={() => setMode('both')}>Side by side</button>
          <button type="button" aria-pressed={mode === 'tuned'} disabled={!published} onClick={() => setMode('tuned')}>Tuned</button>
          <button type="button" aria-pressed={mode === 'base'} onClick={() => setMode('base')}>Base</button>
        </div>
      </div>
      {!published && <p className="fx-small">Publish the model to try your tuned version; the base model answers until then.</p>}
      {turns.map((t, i) => (
        <div key={i} className="fx-compare-row">
          <div className="fx-bubble is-user">{t.q}</div>
          <div className={`fx-compare-cols${t.sides.length === 1 ? ' is-one' : ''}`}>
            {t.sides.map((s) => (
              <div key={s} className={`fx-answer${s === 'tuned' ? ' is-tuned' : ''}`}>
                <small>{s === 'tuned' ? 'Tuned' : 'Base'}</small>
                <p>{t.row[s]?.text || t.row[s]?.note || '—'}</p>
              </div>
            ))}
          </div>
        </div>
      ))}
      <div className="fx-row fx-nowrap">
        <input ref={focusRef} className="fx-input fx-grow" value={prompt} maxLength={2000} placeholder="Ask something…" enterKeyHint="send" aria-label="Your question"
          onKeyDown={(e) => { if (e.key === 'Enter') ask() }} onChange={(e) => setPrompt(e.target.value)} />
        <button type="button" className="fx-btn fx-btn-primary" disabled={!prompt.trim() || act.busy} onClick={ask}>{act.busy ? <Spinner /> : 'Ask'}</button>
      </div>
      <p className="fx-small">Short answers, temperature 0. Billed per token by Fireworks.</p>
      {act.error && <Problem text={act.error} title="No answer" />}
    </section>
  )
}

// ---------------------------------------------------------------- sheets

function ContinueSheet({ api, run, open, onClose, onDone }) {
  const perEpoch = run.estimate?.steps_per_epoch || 1
  const [choice, setChoice] = useState('epoch')
  const [steps, setSteps] = useState(String(Math.min(perEpoch, 10)))
  const [est, setEst] = useState(null)
  const [limit, setLimit] = useState('')
  const act = useAsync()
  const look = useAsync()
  const body = choice === 'epoch' ? { epochs: 1 } : { steps: Number(steps) }
  const stepsOk = choice === 'epoch' || (Number(steps) >= 1 && Number(steps) <= 1000)
  useEffect(() => {
    if (!open || !stepsOk) return undefined
    let live = true
    look.run(async () => { const out = await api.continueRun(run.id, { ...body, dry_run: true }); if (live) setEst(out) })
    return () => { live = false }
  }, [open, choice, steps]) // eslint-disable-line react-hooks/exhaustive-deps
  const paid = est && !est.free
  const limitOk = !paid || Number(limit) >= (est?.cost_usd || 0)
  async function go_() {
    const out = await act.run(() => api.continueRun(run.id, { ...body, confirm_paid: paid ? { approved: true, max_cost_usd: Number(limit) } : undefined }))
    if (out) onDone()
  }
  return (
    <Sheet open={open} title="Continue training" onClose={onClose}
      actions={(close) => <>
        <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Cancel</button>
        <button type="button" className="fx-btn fx-btn-strong" onClick={go_} disabled={act.busy || !est || !stepsOk || !limitOk}>{act.busy ? 'Starting…' : 'Continue'}</button>
      </>}>
      <p className="fx-p">Picks up from the state saved at step {run.progress?.step} (weights and optimizer) and trains further. Earlier versions stay saved.</p>
      <div className="fx-seg" role="group" aria-label="How much more">
        <button type="button" aria-pressed={choice === 'epoch'} onClick={() => setChoice('epoch')}>One more pass ({perEpoch} steps)</button>
        <button type="button" aria-pressed={choice === 'steps'} onClick={() => setChoice('steps')}>A number of steps</button>
      </div>
      {choice === 'steps' && (
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-cont-n">Extra steps</label>
          <input id="fx-cont-n" className={`fx-input${stepsOk ? '' : ' is-bad'}`} inputMode="numeric" value={steps} onChange={(e) => setSteps(e.target.value.replace(/\D/g, ''))} />
        </div>
      )}
      {look.error ? <Problem text={look.error} title="Can’t continue this run" /> : est && (
        <Kv rows={[
          ['Steps', `${est.from_step} → ${est.to_step}`],
          ['Cost', est.free ? 'Free' : fmtUsd(est.cost_usd)],
        ]} />
      )}
      {paid && (
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-cont-limit">Spending limit (USD)</label>
          <input id="fx-cont-limit" className={`fx-input${limitOk ? '' : ' is-bad'}`} inputMode="decimal" value={limit} onChange={(e) => setLimit(e.target.value.replace(/[^0-9.]/g, ''))} />
        </div>
      )}
      {act.error && <Problem text={act.error} title="Didn’t continue" />}
    </Sheet>
  )
}

function RenameSheet({ api, run, open, onClose, onDone }) {
  const [label, setLabel] = useState(run.label)
  const act = useAsync()
  useEffect(() => { if (open) setLabel(run.label) }, [open, run.label])
  async function save() { if (await act.run(() => api.renameRun(run.id, label.trim()))) onDone() }
  return (
    <Sheet open={open} title="Rename" onClose={onClose}
      actions={(close) => <>
        <button type="button" className="fx-btn fx-btn-secondary" onClick={close}>Cancel</button>
        <button type="button" className="fx-btn fx-btn-strong" onClick={save} disabled={act.busy || !label.trim()}>Save</button>
      </>}>
      <div className="fx-field">
        <label className="fx-label" htmlFor="fx-rename">Name</label>
        <input id="fx-rename" className="fx-input" maxLength={80} value={label} onChange={(e) => setLabel(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && label.trim()) save() }} />
      </div>
      {act.error && <p className="fx-err" role="alert">{act.error}</p>}
    </Sheet>
  )
}

function DataSheet({ api, run, open, onClose }) {
  const [ds, setDs] = useState(null)
  const load = useAsync()
  useEffect(() => { if (open && !ds) load.run(async () => setDs(await api.dataset(run.dataset_id))) }, [open]) // eslint-disable-line react-hooks/exhaustive-deps
  const Rows = ({ rows }) => rows.map((c, i) => (
    <div key={i} className="fx-chat">
      {c.filter((m) => m.role !== 'system').slice(-2).map((m, j) => <div key={j} className={`fx-bubble is-${m.role === 'assistant' ? 'assistant' : 'user'}`}>{m.content}</div>)}
    </div>
  ))
  return (
    <Sheet open={open} title={run.dataset_name || 'Training data'} onClose={onClose} wide>
      {load.error && <Problem text={load.error} />}
      {!ds && !load.error && <Spinner label="Loading…" />}
      {ds && (
        <>
          <p className="fx-p">{ds.counts.train} examples to train on, {ds.counts.eval} held out. Showing the first few of each.</p>
          <h3 className="fx-h2">Trained on</h3>
          <div className="fx-samples"><Rows rows={(ds.train || []).slice(0, 8)} /></div>
          {(ds.eval || []).length > 0 && <><h3 className="fx-h2">Held out</h3><div className="fx-samples"><Rows rows={(ds.eval || []).slice(0, 5)} /></div></>}
          <p className="fx-small fx-mono">SHA-256 {ds.sha256}</p>
        </>
      )}
    </Sheet>
  )
}

// ---------------------------------------------------------------- page

export default function RunPage({ api, state, refresh, runId, focus, go, home, conn }) {
  const [run, setRun] = useState(null)
  const [error, setError] = useState('')
  const [sheet, setSheet] = useState(null) // 'stop' | 'continue' | 'rename' | 'data'
  const [publishing, setPublishing] = useState(null)
  const stop = useAsync()
  const tryRef = useRef(null)
  const trySection = useRef(null)

  const load = useCallback(async () => {
    try { setRun(await api.run(runId)); setError('') } catch (e) { setError(e.message) }
  }, [api, runId])
  useEffect(() => { load() }, [load])
  const active = run && ACTIVE_RUN.has(run.status)
  const pubActive = run && (run.publishes || []).some((p) => ACTIVE_PUB.has(p.status) || (p.status === 'published' && p.picker?.state === 'pending'))
  usePoll(load, active ? 4000 : 6000, !!(active || pubActive || run?.status === 'planned' || (run && reportPending(run))))
  const reload = () => { load(); refresh() }
  const scrollToTry = () => { trySection.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' }); setTimeout(() => tryRef.current?.focus?.(), 350) }
  useEffect(() => { if (run && focus === 'try') scrollToTry() }, [!!run, focus]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!run) {
    return (
      <div className="fx-page">
        <TopBar title="Run" onBack={home} />
        {error ? <Problem text={error} title="Couldn’t load this run" /> : <Spinner label="Loading the run…" />}
      </div>
    )
  }
  if (run.status === 'planned') return <PlanPage api={api} state={state} run={run} refresh={refresh} reload={load} home={home} go={go} conn={conn} />

  async function doStop() {
    const out = await stop.run(() => api.stopRun(runId))
    if (out) { setSheet(null); reload() }
  }

  const p = run.progress || {}
  const done = ['completed', 'stopped', 'failed'].includes(run.status)
  const hasAdapter = (run.checkpoints || []).length > 0
  const current = (run.publishes || []).find((x) => !['unpublished', 'failed'].includes(x.status))
  const published = current?.status === 'published'
  const lastFailedPub = !current && (run.publishes || []).find((x) => x.status === 'failed')
  const canPublish = done && hasAdapter && run.servable && !current
  const best = (run.checkpoints || []).find((c) => c.best)
  const latest = (run.checkpoints || []).at(-1)
  const runAudit = (state.audit || []).filter((a) => a.run_id === run.id)
  const elapsed = (run.finished_at || Date.now() / 1000) - (run.started_at || run.created_at)
  const decision = run.plan?.decision

  // The one main action for this state; everything else is secondary.
  let primary = null
  if (active && !run.stop_requested) primary = <button type="button" className="fx-btn fx-btn-danger fx-btn-block" onClick={() => setSheet('stop')}><Stop width={16} height={16} aria-hidden="true" />Stop training</button>
  // With a report, its "Publish step N" is the one publish button.
  else if (canPublish && !run.report?.recommended) primary = <button type="button" className="fx-btn fx-btn-strong fx-btn-block" onClick={() => setPublishing(latest)}>Publish to my model picker</button>
  else if (published) primary = <button type="button" className="fx-btn fx-btn-strong fx-btn-block" onClick={scrollToTry}>Try it</button>
  const secondary = done && run.status !== 'rejected' && [
    run.can_continue && <button key="c" type="button" className="fx-btn fx-btn-secondary" onClick={() => setSheet('continue')}><Play width={15} height={15} aria-hidden="true" />Continue training</button>,
    !published && hasAdapter && <button key="t" type="button" className="fx-btn fx-btn-secondary" onClick={scrollToTry}>Try it</button>,
  ].filter(Boolean)

  return (
    <div className="fx-page is-wide">
      <TopBar title={run.label} sub={`${shortModel(run.base_model)} · ${fmtWhen(run.created_at)}`} onBack={home}
        right={run.status !== 'rejected' && <button type="button" className="fx-btn fx-btn-icon" aria-label="Rename" onClick={() => setSheet('rename')}><Edit width={18} height={18} aria-hidden="true" /></button>} />

      {run.status === 'rejected' ? (
        <section className="fx-panel">
          <StatusChip map={RUN_STATUS} status="rejected" />
          <p className="fx-p">You rejected this plan {fmtWhen(decision?.at)}{decision?.reason ? `: “${decision.reason}”` : ''}. Nothing was trained.</p>
          <div className="fx-small"><Who by={run.plan?.proposed_by} verb="Proposed by" /></div>
        </section>
      ) : (
        <>
          <StatusBlock run={run} go={go} />
          <EndReport run={run} current={current} canPublish={canPublish} onPublish={setPublishing} go={go} />
          <section className="fx-panel" aria-label="Loss per step">
            <LossChart metrics={run.metrics} evals={run.evals} totalSteps={p.total_steps} />
            {(run.metrics || []).length > 0 && <p className="fx-small">Lower is better. If held-out rises while training keeps falling, it is memorising; pick an earlier version or train fewer passes.</p>}
          </section>
          {(primary || (secondary && secondary.length > 0)) && (
            <div className="fx-actionbar">
              {primary}
              {secondary && secondary.length > 0 && <div className="fx-actions">{secondary}</div>}
            </div>
          )}
          {done && !hasAdapter && run.status !== 'failed' && <Callout tone="info" title="Nothing to publish">The run stopped before any training step finished.</Callout>}
          {done && hasAdapter && !run.servable && (
            <Callout tone="info" title="Training only">Fireworks can’t serve {shortModel(run.base_model)} add-ons per token, so this model can’t be used in Möbius. It stays saved in your Fireworks account.</Callout>
          )}
          {lastFailedPub && <Problem text={lastFailedPub.error} title="The last publish failed" onConnect={() => go({ name: 'settings' })} />}
          {current && <PublishedPanel api={api} pub={current} reload={reload} />}
          {done && <Checkpoints run={run} current={current} onPublish={setPublishing} />}
          {!run.report && done && hasAdapter && best && latest && best.step !== latest.step && !current && (
            <Callout tone="info" title={`Step ${best.step} scored better on held-out examples`}>Its held-out loss was {fmtLoss(best.eval_loss)} against {fmtLoss(latest.eval_loss)} at the end. You can publish that version instead.</Callout>
          )}
          {done && hasAdapter && <div ref={trySection}><TryPanel api={api} run={run} published={published} focusRef={tryRef} /></div>}
          {published && <ScorePanel api={api} run={run} go={go} />}
        </>
      )}

      <button type="button" className="fx-run fx-datarow" onClick={() => setSheet('data')}>
        <div className="fx-run-main">
          <span className="fx-run-title">Training data</span>
          <span className="fx-run-meta"><span>{run.dataset_name}</span>{run.counts && <span>{run.counts.train} trained · {run.counts.eval} held out{run.counts.skipped ? ` · ${run.counts.skipped} skipped` : ''}</span>}</span>
        </div>
        <span className="fx-small">View</span>
      </button>

      <details className="fx-panel fx-details">
        <summary className="fx-h3">Details</summary>
        <Kv rows={[
          ['Started by', <Who key="w" by={run.by} verb="" />],
          decision?.status === 'started' && ['Plan started by', <Who key="d" by={decision.by} verb="" />],
          decision?.changes && Object.keys(decision.changes).length > 0 && ['Your changes to the plan', Object.entries(decision.changes).map(([k, v]) => `${k}: ${v.from} → ${v.to}`).join('; ')],
          ['Queued', fmtWhen(run.created_at)],
          run.started_at && ['Began', fmtWhen(run.started_at)],
          run.finished_at && ['Finished', `${fmtWhen(run.finished_at)} (${fmtDuration(elapsed)})`],
          ['Base model', <span key="b" className="fx-mono">{run.base_model}</span>],
          ['Steps', `${p.step || 0} of ${p.total_steps || '?'}`],
          ['Passes (epochs)', run.params?.epochs],
          ['Learning rate', `${fmtLr(run.params?.learning_rate)} (${run.params?.schedule})`],
          ['LoRA rank', run.params?.lora_rank],
          ['Batch size', run.params?.batch_size],
          ['Max length', `${run.params?.max_seq_len} tokens`],
          ['Held-out check every', `${run.params?.eval_every} steps`],
          ['Checkpoint every', run.params?.checkpoint_every ? `${run.params.checkpoint_every} steps` : 'final only'],
          ['Stop automatically', run.params?.auto_stop ? 'when held-out loss stops improving (keeps the best version)' : 'off'],
          ['Tokens trained', fmtTokens(p.tokens_trained || 0)],
          ['Cost', run.free ? 'Free tier' : `${fmtUsd(p.cost_usd)} (estimate ${fmtUsd(run.estimate?.cost_usd)})`],
          run.approval && ['Spending approval', `up to ${fmtUsd(run.approval.max_cost_usd)}`],
          ['Dataset SHA-256', <span key="h" className="fx-mono">{run.dataset_sha256}</span>],
          (run.segments || []).length > 0 && ['Continued', run.segments.map((s) => `${s.from_step}→${s.to_step}`).join(', ')],
        ]} />
        <h3 className="fx-h2">What happened</h3>
        <ul className="fx-events">
          {[...(run.events || [])].reverse().map((e, i) => (
            <li key={i} className={`is-${e.level}`}>
              <time>{new Date(e.t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</time>
              <span>{e.text}</span>
            </li>
          ))}
        </ul>
        {runAudit.length > 0 && (
          <>
            <h3 className="fx-h2">Activity</h3>
            <ul className="fx-audit is-plain">
              {runAudit.map((a, i) => (
                <li key={i}>
                  <span className="fx-audit-what">{describeAudit(a)}</span>
                  <span className="fx-audit-meta"><span>{fmtWhen(a.t)}</span><Who by={a.by} verb="By" compact /></span>
                </li>
              ))}
            </ul>
          </>
        )}
      </details>

      <Sheet open={sheet === 'stop'} title="Stop training?" onClose={() => { setSheet(null); stop.setError('') }}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={stop.busy}>Keep training</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" onClick={doStop} disabled={stop.busy}>{stop.busy ? 'Stopping…' : 'Stop'}</button>
        </>}>
        <p className="fx-p">
          {(p.step || 0) > 0 ? `The step in flight finishes, then what was trained so far is saved and can still be published or continued.` : 'No step has finished yet, so there will be nothing to publish.'}
          {!run.free && ' Billing stops once the session ends.'}
        </p>
        {stop.error && <p className="fx-err" role="alert">{stop.error}</p>}
      </Sheet>
      <ContinueSheet api={api} run={run} open={sheet === 'continue'} onClose={() => setSheet(null)} onDone={() => { setSheet(null); reload() }} />
      <RenameSheet api={api} run={run} open={sheet === 'rename'} onClose={() => setSheet(null)} onDone={() => { setSheet(null); reload() }} />
      <DataSheet api={api} run={run} open={sheet === 'data'} onClose={() => setSheet(null)} />
      {publishing && <PublishSheet api={api} run={run} checkpoint={publishing} onClose={() => setPublishing(null)} onDone={() => { setPublishing(null); reload() }} />}
    </div>
  )
}
