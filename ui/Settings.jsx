import { useEffect, useState } from 'react'
import { Check, ChevronRight, ExternalLink, Globe, History, Key, Reload } from '@openai/apps-sdk-ui/components/Icon'
import { Problem, Sheet, Spinner, StatusChip, TopBar, UNDO_REFUSAL, fmtAgo, shortModel, useAsync } from './common.jsx'
import { PickerModelsRow, canManagePicker, usePickerModels } from './PickerModels.jsx'
import { JOB_STATUS, useUseCases } from './UseCase.jsx'

const STEP_STATE = {
  none: [0, 'Connect your Fireworks key'],
  pending: [0, 'Waiting for your approval'],
  denied: [0, 'You declined the key request'],
  paused: [0, 'Switched off in Settings › Keys'],
  error: [2, 'Fireworks refused the connection'],
  sites_pending: [1, 'Waiting for you to allow training access'],
  sites_denied: [1, 'Training access was declined'],
  checking: [2, 'Checking your account…'],
  ready: [3, 'Ready to train'],
}

function Step({ n, at, title, done, children }) {
  const state = at > n ? 'is-done' : at === n ? 'is-now' : ''
  return (
    <li className={state}>
      <i aria-hidden="true">{at > n ? <Check width={14} height={14} /> : null}</i>
      <span className="fx-grow">
        <span>{title}</span>
        {at === n && children && <span className="fx-small" style={{ display: 'block', marginTop: 2 }}>{children}</span>}
        {at > n && done && <span className="fx-small" style={{ display: 'block', marginTop: 2 }}>{done}</span>}
      </span>
    </li>
  )
}

function Manage({ api, refresh }) {
  const [sessions, setSessions] = useState(null)
  const [loaded, setLoaded] = useState(null)
  const [err, setErr] = useState('')
  const [confirm, setConfirm] = useState(null)
  const act = useAsync()

  async function load() {
    setErr('')
    const [s, l] = await Promise.allSettled([api.sessions(), api.loaded()])
    if (s.status === 'fulfilled') setSessions(s.value.sessions || [])
    if (l.status === 'fulfilled') setLoaded(l.value)
    const failed = [s, l].find((x) => x.status === 'rejected')
    if (failed) setErr(failed.reason?.message || 'Could not list your Fireworks sessions.')
  }
  useEffect(() => { load() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  async function doIt() {
    const c = confirm
    const ok = await act.run(() => (c.kind === 'session' ? api.endSession(c.id) : api.unload(c.id)))
    if (ok !== undefined) { setConfirm(null); load(); refresh() }
  }

  const live = (sessions || []).filter((s) => !/DELETED|ENDED|EXPIRED|TERMINATED/i.test(s.state || ''))
  return (
    <>
      <section className="fx-section">
        <div className="fx-section-head">
          <h2 className="fx-h2">Training sessions on Fireworks</h2>
          <button type="button" className="fx-btn fx-btn-ghost" style={{ minHeight: 36 }} onClick={load} aria-label="Refresh sessions"><Reload width={16} height={16} aria-hidden="true" /></button>
        </div>
        <p className="fx-help">Free training allows one session per model at a time. End a session you don’t need if a new run is waiting for the slot.</p>
        {err && <Problem text={err} />}
        {sessions === null && !err ? <Spinner label="Asking Fireworks…" /> : live.length === 0 ? (
          <div className="fx-empty"><span>No open training sessions.</span></div>
        ) : (
          <div className="fx-list">
            {live.map((s) => (
              <div key={s.session_id} className="fx-run" style={{ cursor: 'default' }}>
                <div className="fx-run-main">
                  <span className="fx-run-title">{s.run_label || 'Not started by Fireworks Lab'}</span>
                  <span className="fx-run-meta"><span>{shortModel(s.base_model)}</span><span>{s.state}</span><span className="fx-mono">{s.session_id}</span></span>
                </div>
                {!['queued', 'preparing', 'starting', 'training', 'saving', 'stopping'].includes(s.run_status) && (
                  <button type="button" className="fx-btn fx-btn-secondary" onClick={() => setConfirm({ kind: 'session', id: s.session_id, label: s.run_label || s.session_id })}>End</button>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="fx-section">
        <h2 className="fx-h2">Models loaded for use</h2>
        <p className="fx-help">Fireworks serves up to {loaded?.limit_per_base || 3} tuned models per base model. Unloading frees a slot; the model stays saved in your Fireworks account.</p>
        {loaded === null && !err ? <Spinner label="Asking Fireworks…" /> : (loaded?.loaded || []).length === 0 ? (
          <div className="fx-empty"><span>No tuned models are loaded.</span></div>
        ) : (
          <div className="fx-list">
            {loaded.loaded.map((d) => (
              <div key={d.name} className="fx-run" style={{ cursor: 'default' }}>
                <div className="fx-run-main">
                  <span className="fx-run-title">{d.label || shortModel(d.model)}</span>
                  <span className="fx-run-meta"><span>on {shortModel(d.base_model) || 'unknown base'}</span><span>{d.state}</span>{d.created && <span>{fmtAgo(Date.parse(d.created) / 1000)}</span>}</span>
                </div>
                <button type="button" className="fx-btn fx-btn-secondary" onClick={() => setConfirm({ kind: 'adapter', id: d.name, label: d.label || shortModel(d.model) })}>Unload</button>
              </div>
            ))}
          </div>
        )}
      </section>

      <Sheet open={!!confirm} title={confirm?.kind === 'session' ? 'End this training session?' : 'Unload this model?'}
        onClose={() => { setConfirm(null); act.setError('') }}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Cancel</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" onClick={doIt} disabled={act.busy}>{act.busy ? 'Working…' : confirm?.kind === 'session' ? 'End session' : 'Unload'}</button>
        </>}>
        <p className="fx-p">
          {confirm?.kind === 'session'
            ? <>“{confirm?.label}” will lose anything it hasn’t saved. Its training slot becomes free for a new run.</>
            : <>“{confirm?.label}” stops answering and leaves your model picker. It stays saved in your Fireworks account and you can publish it again.</>}
        </p>
        {act.error && <p className="fx-err" role="alert">{act.error}</p>}
      </Sheet>
    </>
  )
}

const POLICIES = [
  ['auto_free', 'Start free runs automatically', 'Free-tier runs start right away. Anything that costs money still waits for you.'],
  ['always_ask', 'Always ask me', 'Every run an agent wants appears under “Waiting for you”; nothing trains until you tap Start.'],
]

function AgentRuns({ api, state, refresh }) {
  const current = state.settings?.agent_runs || 'auto_free'
  const act = useAsync()
  async function pick(value) {
    if (value === current) return
    if (await act.run(() => api.saveSettings({ agent_runs: value }))) refresh()
  }
  return (
    <section className="fx-section" aria-labelledby="fx-set-agent">
      <h2 className="fx-h2" id="fx-set-agent">When an agent wants to train</h2>
      <div className="fx-picks" role="radiogroup" aria-labelledby="fx-set-agent">
        {POLICIES.map(([value, title, help]) => (
          <button key={value} type="button" role="radio" aria-checked={current === value} className="fx-pick" disabled={act.busy} onClick={() => pick(value)}>
            <span className="fx-pick-radio" aria-hidden="true">{current === value && <Check width={14} height={14} />}</span>
            <span className="fx-pick-main"><span className="fx-pick-title">{title}</span><span className="fx-small">{help}</span></span>
          </button>
        ))}
      </div>
      {act.error && <Problem text={act.error} title="Not saved" />}
    </section>
  )
}

// Spending cap of the automatic score after publishing a run's recommended version.
function ScoreCap({ api, state, refresh }) {
  const saved = state.settings?.auto_score_max_usd ?? 0.5
  const [value, setValue] = useState(String(saved))
  const act = useAsync()
  useEffect(() => { setValue(String(saved)) }, [saved])
  const n = Number(value)
  const ok = value.trim() !== '' && n >= 0.05 && n <= 5
  async function save() { if (ok && n !== saved && await act.run(() => api.saveSettings({ auto_score_max_usd: n }))) refresh() }
  return (
    <section className="fx-section" aria-labelledby="fx-set-score">
      <h2 className="fx-h2" id="fx-set-score">Scoring after you publish</h2>
      <div className="fx-panel">
        <p className="fx-p">Publishing a run’s recommended version also scores it: a judge compares it with the base model on up to 8 held-out examples. Fireworks bills those calls; scoring stops at this limit.</p>
        <div className="fx-row fx-nowrap">
          <label className="fx-label" htmlFor="fx-set-cap">Limit per score (USD)</label>
          <input id="fx-set-cap" className={`fx-input${ok ? '' : ' is-bad'}`} inputMode="decimal" style={{ maxWidth: 110 }} value={value}
            onChange={(e) => setValue(e.target.value.replace(/[^0-9.]/g, ''))} onBlur={save} onKeyDown={(e) => { if (e.key === 'Enter') save() }} />
          {act.busy && <Spinner />}
        </div>
        {!ok && <p className="fx-err">Between $0.05 and $5.00.</p>}
        {act.error && <Problem text={act.error} title="Not saved" />}
      </div>
    </section>
  )
}

function UseCases({ api, go }) {
  const uc = useUseCases(api)
  if (!uc.available) return null
  return (
    <section className="fx-section" aria-labelledby="fx-set-uc">
      <h2 className="fx-h2" id="fx-set-uc">Training data from a website or documents</h2>
      <div className="fx-list">
        <button type="button" className="fx-run" onClick={() => go({ name: 'usecase' })}>
          <Globe width={18} height={18} aria-hidden="true" />
          <div className="fx-run-main"><span className="fx-run-title">Build a company bot dataset</span><span className="fx-run-meta"><span>Reads your site or documents and writes examples for you to review</span></span></div>
          <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
        </button>
        {(uc.jobs || []).slice(0, 5).map((j) => (
          <button key={j.id} type="button" className="fx-run" onClick={() => go({ name: 'job', id: j.id })}>
            <div className="fx-run-main">
              <div className="fx-between"><span className="fx-run-title">{j.name}</span><StatusChip map={JOB_STATUS} status={j.status} /></div>
              <span className="fx-run-meta"><span>{j.status_detail}</span></span>
            </div>
            <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
          </button>
        ))}
      </div>
    </section>
  )
}

function PickerModels({ api }) {
  const { picker, reload } = usePickerModels(api)
  return (
    <section className="fx-section" aria-labelledby="fx-set-picker">
      <h2 className="fx-h2" id="fx-set-picker">Models in Möbius</h2>
      <div className="fx-list"><PickerModelsRow picker={picker} reload={reload} /></div>
    </section>
  )
}

export default function Settings({ api, state, refresh, conn, connect, declined, reviewRefusal, checking, home, go }) {
  const [at, label] = STEP_STATE[conn.phase] || STEP_STATE.none
  const models = state.catalog?.models || []
  const actionText = conn.phase === 'none' ? 'Connect Fireworks' : conn.phase === 'ready' ? 'Check again' : declined ? 'Open Keys settings' : 'Check again'
  return (
    <div className="fx-page">
      <TopBar title="Settings" sub={label} onBack={home} />
      {conn.ready && canManagePicker() && <PickerModels api={api} />}
      <AgentRuns api={api} state={state} refresh={refresh} />
      <ScoreCap api={api} state={state} refresh={refresh} />
      <section className="fx-section" aria-labelledby="fx-set-conn">
        <h2 className="fx-h2" id="fx-set-conn">Connection</h2>
        <div className="fx-panel">
          <ol className="fx-pubsteps">
            <Step n={0} at={at} title="Your Fireworks key is in the Möbius key vault"
              done="Fireworks Lab borrows it for each call and never sees it.">
              {conn.phase === 'pending' ? 'Möbius shows a key request over this app. Approve it there, pasting a Fireworks API key if asked (fireworks.ai → Settings → API Keys).'
                : conn.phase === 'paused' ? 'Turn Fireworks Lab back on for the fireworks key in Settings › Keys.'
                : conn.phase === 'denied' ? `You declined the request. ${UNDO_REFUSAL}`
                : 'Tap Connect Fireworks. Möbius asks you for the key in its own dialog, so it never passes through this app.'}
            </Step>
            <Step n={1} at={at} title="Training addresses are allowed" done="Training, checkpoints, publishing and chat answers on api.fireworks.ai.">
              {conn.phase === 'sites_denied' ? `You declined training access. ${UNDO_REFUSAL}` : 'Approve the request for training access that Möbius shows over this app.'}
            </Step>
            <Step n={2} at={at} title="Fireworks confirms your account" done={<span className="fx-mono">{conn.account}</span>}>
              {conn.phase === 'checking' ? 'Checking…' : null}
            </Step>
          </ol>
          {conn.phase === 'error' && <Problem text={conn.error} title="Fireworks refused the connection" />}
          {conn.phase === 'ready' && <p className="fx-small">{models.length ? `${models.length} base models can be fine-tuned on your account.` : 'Model list not loaded yet.'}</p>}
          <div className="fx-actions">
            <button type="button" className={`fx-btn ${conn.ready ? 'fx-btn-secondary' : 'fx-btn-primary'}`} disabled={checking && !declined}
              onClick={() => (declined ? reviewRefusal() : connect({ refreshModels: true }))}>
              {checking && !declined ? <Spinner label="Checking…" /> : <>{conn.ready ? <Reload width={16} height={16} aria-hidden="true" /> : <Key width={16} height={16} aria-hidden="true" />}{actionText}</>}
            </button>
            <a className="fx-btn fx-btn-ghost" href="https://app.fireworks.ai/settings/users/api-keys" target="_blank" rel="noopener noreferrer">
              Fireworks API keys<ExternalLink width={14} height={14} aria-hidden="true" />
            </a>
          </div>
        </div>
      </section>
      <div className="fx-list">
        <button type="button" className="fx-run" onClick={() => go({ name: 'audit' })}>
          <History width={18} height={18} aria-hidden="true" />
          <div className="fx-run-main"><span className="fx-run-title">Activity log</span><span className="fx-run-meta"><span>Who did what, when, with which settings</span></span></div>
          <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
        </button>
      </div>
      <UseCases api={api} go={go} />
      {conn.ready && <Manage api={api} refresh={refresh} />}
    </div>
  )
}
