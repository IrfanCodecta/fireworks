import { useState } from 'react'
import { Chat, ChevronRight, Key, Robot, Settings } from '@openai/apps-sdk-ui/components/Icon'
import { ACTIVE_RUN } from './api.js'
import { PickerModelsRow, canManagePicker, usePickerModels } from './PickerModels.jsx'
import { JOB_STATUS, useUseCases } from './UseCase.jsx'
import {
  ASK_DRAFT, Callout, PUB_STATUS, RUN_STATUS, Sheet, Spinner, StatusChip, UNDO_REFUSAL, Who, askAgent,
  fmtAgo, fmtDuration, fmtLoss, fmtUsd, shortModel, useAsync,
} from './common.jsx'

const CONNECT_TEXT = {
  none: ['Connect your Fireworks account', 'Fireworks Lab trains on your own Fireworks account. Your key goes straight into the Möbius key vault.', 'Connect Fireworks'],
  pending: ['Waiting for your approval', 'Möbius is showing a key request over this app. Approve it there (paste your Fireworks API key if it asks).', 'Check again'],
  sites_pending: ['Allow training access', 'Fireworks Lab also needs to reach the training addresses. Approve the request Möbius shows over this app.', 'Check again'],
  sites_denied: ['Training access was declined', `Fireworks Lab can’t train without it. ${UNDO_REFUSAL}`, 'Open Keys settings'],
  denied: ['Key request declined', `Fireworks Lab can’t train without your Fireworks key. ${UNDO_REFUSAL}`, 'Open Keys settings'],
  paused: ['Switched off in Settings › Keys', 'Turn Fireworks Lab back on for the fireworks key in Settings › Keys, then check again.', 'Check again'],
  error: ['Fireworks didn’t accept the connection', null, 'Open settings'],
  checking: ['Checking your Fireworks account…', null, null],
}
const DOT = { ready: ['ok', 'Fireworks connected'], checking: ['wait', 'Checking Fireworks'], pending: ['wait', 'Waiting for your key approval'], sites_pending: ['wait', 'Waiting for training access'] }

// One line saying what a run is doing, in the owner's words.
export function runLine(run) {
  const p = run.progress || {}
  if (run.waiting) return 'Paused: ' + run.waiting.split('. ')[0]
  if (run.status === 'training') {
    if (!p.step && !(run.last_loss != null)) return 'First step warming up'
    return `Step ${p.step || 0} of ${p.total_steps || '?'}${p.eta_seconds ? ` · about ${fmtDuration(p.eta_seconds)} left` : ''}`
  }
  if (run.status === 'preparing') return run.prep?.total ? `Preparing examples ${run.prep.done} of ${run.prep.total}` : 'Preparing examples'
  if (run.status === 'queued') return 'Starting within a minute'
  if (run.status === 'starting') return 'Opening a training session'
  if (run.status === 'resuming') return 'Loading the saved state to continue'
  if (run.status === 'saving') return 'Saving the trained model'
  if (run.status === 'stopping') return 'Stopping after this step'
  return ''
}

function pct(run) {
  const p = run.progress || {}
  return p.total_steps ? Math.min(100, Math.round(((p.step || 0) / p.total_steps) * 100)) : 0
}

function PlanCard({ run, onOpen }) {
  const plan = run.plan || {}
  const ds = plan.dataset || {}
  const cost = run.free ? 'Free' : fmtUsd(run.estimate?.cost_usd)
  return (
    <article className="fx-plan" aria-labelledby={`fx-plan-${run.id}`}>
      <div className="fx-plan-who">
        <Who by={plan.proposed_by} verb="Proposed by" compact />
        <span>· {fmtAgo(plan.proposed_at || run.created_at)}</span>
      </div>
      <h3 className="fx-plan-title" id={`fx-plan-${run.id}`}>{run.label}</h3>
      {plan.note && <p className="fx-plan-note">{plan.note}</p>}
      <p className="fx-plan-facts">
        {shortModel(run.base_model)} · {ds.counts?.train ?? '?'} examples · {run.params?.epochs} passes · <strong>{cost}</strong>
      </p>
      <button type="button" className="fx-btn fx-btn-strong fx-btn-block" onClick={onOpen}>Review plan</button>
    </article>
  )
}

function ActiveRow({ run, onOpen }) {
  const indeterminate = !['training', 'saving', 'stopping'].includes(run.status) || (run.status === 'training' && !run.progress?.step)
  return (
    <button type="button" className="fx-run" onClick={onOpen}>
      <div className="fx-run-main">
        <span className="fx-run-title">{run.label}</span>
        <span className="fx-run-meta"><span>{runLine(run)}</span></span>
        <div className={`fx-bar${indeterminate ? ' is-indeterminate' : ''}`} role="progressbar" aria-label={`${run.label} progress`}
          aria-valuenow={indeterminate ? undefined : pct(run)} aria-valuemin={0} aria-valuemax={100}>
          <i style={{ width: `${pct(run)}%` }} />
        </div>
      </div>
      <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
    </button>
  )
}

function ModelRow({ pub, run, hidden, onTry, onUnpublish, onOpen }) {
  const live = pub.status === 'published'
  const picker = pub.picker?.state
  const where = !live ? null : picker === 'registered' ? (hidden ? 'Hidden from your model picker' : 'In your model picker') : picker === 'waiting_restart' ? 'In the picker after Möbius restarts' : 'Adding to your model picker…'
  return (
    <div className="fx-model">
      <button type="button" className="fx-model-main" onClick={onOpen}>
        <span className="fx-run-title">{pub.label}</span>
        <span className="fx-run-meta">
          {!live && <StatusChip map={PUB_STATUS} status={pub.status} />}
          {where && <span>{where}</span>}
          {run && <span>from “{run.label}”</span>}
        </span>
      </button>
      {live && (
        <div className="fx-model-actions">
          <button type="button" className="fx-btn fx-btn-primary fx-btn-sm" onClick={onTry}>Try</button>
          <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" onClick={onUnpublish}>Unpublish</button>
        </div>
      )}
    </div>
  )
}

function HistoryRow({ run, onOpen }) {
  const evalNote = run.status === 'rejected' ? (run.plan?.decision?.reason ? `Rejected: ${run.plan.decision.reason}` : 'You rejected this plan')
    : run.last_eval_loss != null ? `held-out loss ${fmtLoss(run.last_eval_loss)}` : run.status === 'failed' ? (run.error || '').split('. ')[0] : ''
  return (
    <button type="button" className="fx-run" onClick={onOpen}>
      <div className="fx-run-main">
        <div className="fx-between">
          <span className="fx-run-title">{run.label}</span>
          <StatusChip map={RUN_STATUS} status={run.status} />
        </div>
        <span className="fx-run-meta">
          <span>{shortModel(run.base_model)}</span>
          {evalNote && <span className="fx-ellipsis">{evalNote}</span>}
          <span>{fmtAgo(run.finished_at || run.created_at)}</span>
        </span>
      </div>
      <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
    </button>
  )
}

function AskHint({ compact }) {
  return (
    <div className={`fx-ask${compact ? ' is-compact' : ''}`}>
      <p className="fx-ask-text">Ask in any chat: <q>{ASK_DRAFT}…</q></p>
      <button type="button" className="fx-btn fx-btn-primary" onClick={() => askAgent()}>
        <Chat width={16} height={16} aria-hidden="true" />Ask the agent
      </button>
    </div>
  )
}

export default function Home({ api, state, conn, connect, declined, reviewRefusal, checking, go, refresh }) {
  const uc = useUseCases(api)
  const { picker, reload: reloadPicker } = usePickerModels(api)
  const managesPicker = conn.ready && canManagePicker()
  const [unpub, setUnpub] = useState(null)
  const act = useAsync()
  const runs = state.runs || []
  const runById = new Map(runs.map((r) => [r.id, r]))
  const plans = runs.filter((r) => r.status === 'planned')
  const active = runs.filter((r) => ACTIVE_RUN.has(r.status))
  const history = runs.filter((r) => !ACTIVE_RUN.has(r.status) && r.status !== 'planned')
  const models = (state.publishes || []).filter((p) => !['unpublished', 'failed'].includes(p.status))
  const jobsWaiting = (uc.jobs || []).filter((j) => ['ready', 'review'].includes(j.status))
  const ct = CONNECT_TEXT[conn.phase]
  const [dotTone, dotLabel] = DOT[conn.phase] || ['bad', ct?.[0] || 'Not connected']
  const empty = !runs.length && !models.length

  async function doUnpublish() {
    const out = await act.run(() => api.unpublish(unpub.id))
    if (out) { setUnpub(null); window.mobius?.signal?.('item_deleted'); refresh() }
  }

  return (
    <div className="fx-page">
      <header className="fx-home-head">
        <div className="fx-mark" aria-hidden="true" />
        <h1 className="fx-home-title">Fireworks Lab</h1>
        <button type="button" className="fx-status" onClick={() => go({ name: 'settings' })} aria-label={`${dotLabel}. Open settings`}>
          <i className={`is-${dotTone}`} aria-hidden="true" />
          <span>{conn.ready ? 'Connected' : dotTone === 'wait' ? 'Waiting' : 'Not connected'}</span>
        </button>
        <button type="button" className="fx-btn fx-btn-icon" aria-label="Settings, connection and activity log" onClick={() => go({ name: 'settings' })}>
          <Settings width={20} height={20} aria-hidden="true" />
        </button>
      </header>

      {!conn.ready && ct && (
        <Callout tone={['denied', 'sites_denied', 'paused', 'error'].includes(conn.phase) ? 'bad' : 'warn'} title={ct[0]}
          action={ct[2] && (
            <button type="button" className="fx-btn fx-btn-primary" disabled={checking && !declined}
              onClick={() => (conn.phase === 'error' ? go({ name: 'settings' }) : declined ? reviewRefusal() : connect({ refreshModels: true }))}>
              {checking && !declined ? <Spinner label="Checking…" /> : <><Key width={16} height={16} aria-hidden="true" />{ct[2]}</>}
            </button>
          )}>
          {ct[1] || conn.error}
        </Callout>
      )}

      {(plans.length > 0 || jobsWaiting.length > 0) && (
        <section className="fx-section" aria-labelledby="fx-wait">
          <h2 className="fx-h2" id="fx-wait">Waiting for you</h2>
          {plans.map((r) => <PlanCard key={r.id} run={r} onOpen={() => go({ name: 'run', id: r.id })} />)}
          {jobsWaiting.length > 0 && (
            <div className="fx-list">
              {jobsWaiting.map((j) => (
                <button key={j.id} type="button" className="fx-run" onClick={() => go({ name: 'job', id: j.id })}>
                  <div className="fx-run-main">
                    <div className="fx-between"><span className="fx-run-title">{j.name}</span><StatusChip map={JOB_STATUS} status={j.status} /></div>
                    <span className="fx-run-meta"><span>{j.status_detail}</span></span>
                  </div>
                  <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {active.length > 0 && (
        <section className="fx-section" aria-labelledby="fx-active">
          <h2 className="fx-h2" id="fx-active">Training now</h2>
          <div className="fx-list">{active.map((r) => <ActiveRow key={r.id} run={r} onOpen={() => go({ name: 'run', id: r.id })} />)}</div>
        </section>
      )}

      {(models.length > 0 || managesPicker) && (
        <section className="fx-section" aria-labelledby="fx-models">
          <h2 className="fx-h2" id="fx-models">Your models</h2>
          <div className="fx-list">
            {models.map((p) => (
              <ModelRow key={p.id} pub={p} run={runById.get(p.run_id)} hidden={picker?.isHidden(p.model)}
                onOpen={() => go({ name: 'run', id: p.run_id })}
                onTry={() => go({ name: 'run', id: p.run_id, focus: 'try' })}
                onUnpublish={() => { act.setError(''); setUnpub(p) }} />
            ))}
            {managesPicker && <PickerModelsRow picker={picker} reload={reloadPicker} />}
          </div>
        </section>
      )}

      {empty ? (
        <div className="fx-empty is-board">
          <div className="fx-empty-mark" aria-hidden="true"><Robot width={26} height={26} /></div>
          <strong>No models yet</strong>
          <span>Tell an agent what the model should learn. It prepares the data and settings, and you decide before anything trains.</span>
          <AskHint />
        </div>
      ) : history.length > 0 && (
        <section className="fx-section" aria-labelledby="fx-hist">
          <h2 className="fx-h2" id="fx-hist">History</h2>
          <div className="fx-list">{history.map((r) => <HistoryRow key={r.id} run={r} onOpen={() => go({ name: 'run', id: r.id })} />)}</div>
        </section>
      )}

      <footer className="fx-home-foot">
        {!empty && <AskHint compact />}
        <button type="button" className="fx-linkbtn" onClick={() => go({ name: 'new' })}>Set up manually</button>
      </footer>

      <Sheet open={!!unpub} title="Unpublish this model?" onClose={() => { setUnpub(null); act.setError('') }}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Keep it</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" onClick={doUnpublish} disabled={act.busy}>{act.busy ? 'Unpublishing…' : 'Unpublish'}</button>
        </>}>
        <p className="fx-p">“{unpub?.label}” leaves your model picker and stops answering. It stays saved in your Fireworks account, so you can publish it again later.</p>
        {act.error && <p className="fx-err" role="alert">{act.error}</p>}
      </Sheet>
    </div>
  )
}
