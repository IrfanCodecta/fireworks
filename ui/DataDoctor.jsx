import { useCallback, useEffect, useRef, useState } from 'react'
import { Check, Sparkles, Stethoscope } from '@openai/apps-sdk-ui/components/Icon'
import { Callout, Problem, Sheet, Spinner, fmtUsd } from './common.jsx'

// The data doctor (service datadoctor/): a compact "Data check" card, a sheet
// listing each finding with its one fix, and "write more examples like these"
// with a review queue. A fix never edits the dataset; it saves a new version
// and onVersion(id) switches the caller to it.

const TONE = { block: 'bad', warn: 'warn', info: 'info' }
const SEVERITY_WORD = { block: 'Must fix', warn: 'Worth fixing', info: 'Good to know' }
const ACTIVE_JOB = new Set(['queued', 'writing'])

function useVisibleInterval(fn, ms, on) {
  const saved = useRef(fn)
  saved.current = fn
  useEffect(() => {
    if (!on) return undefined
    let id = null
    const start = () => { clearInterval(id); id = setInterval(() => saved.current(), ms) }
    const sub = window.mobius?.onVisibilityChange
    if (typeof sub === 'function') {
      const stop = sub((visible) => { clearInterval(id); if (visible) start() })
      return () => { clearInterval(id); stop() }
    }
    start()
    return () => clearInterval(id)
  }, [ms, on])
}

export function DataCheck({ api, datasetId, maxSeqLen, baseModel, onVersion, onSetting, onResult }) {
  const [check, setCheck] = useState(null)
  const [error, setError] = useState('')
  const [open, setOpen] = useState(false)
  const [growOpen, setGrowOpen] = useState(false)
  const [seed, setSeed] = useState(null)

  const load = useCallback(async () => {
    try {
      const out = await api.doctor(datasetId, { max_seq_len: maxSeqLen, base_model: baseModel })
      setCheck(out); setError('')
      onResult?.(out)
      return out
    } catch (e) {
      setError(e.message)
      return null
    }
  }, [api, datasetId, maxSeqLen, baseModel]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { load() }, [load])   // keeps the last check on screen while the next one loads
  const growing = ACTIVE_JOB.has(check?.growth?.status)
  useVisibleInterval(load, 8000, growing && !growOpen)

  if (error && !check) return <Problem text={error} title="The data check didn’t load" />
  if (!check) return <div className="fx-dc"><Spinner label="Checking your data…" /></div>

  const issues = check.findings.filter((f) => f.severity !== 'info')
  const tone = check.blocking ? 'bad' : issues.length ? 'warn' : 'ok'
  const growth = check.growth
  const waiting = growth?.status === 'review' ? growth.counts.pending + growth.counts.accepted : 0

  return (
    <section className={`fx-dc is-${tone}`} aria-label="Data check">
      <div className="fx-dc-head">
        <span className="fx-dc-icon" aria-hidden="true">{tone === 'ok' ? <Check width={16} height={16} /> : <Stethoscope width={16} height={16} />}</span>
        <div className="fx-grow">
          <div className="fx-dc-kicker">Data check{check.version > 1 ? ` · version ${check.version}` : ''}</div>
          <p className="fx-dc-line">{check.headline}</p>
        </div>
        {issues.length > 0
          ? <button type="button" className={`fx-btn ${check.blocking ? 'fx-btn-strong' : 'fx-btn-primary'} fx-btn-sm`} onClick={() => setOpen(true)}>Fix</button>
          : check.findings.length > 0 && <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" onClick={() => setOpen(true)}>Details</button>}
      </div>
      {check.blocking && <p className="fx-dc-note">Training can’t start until the “must fix” problems are fixed. Fixing saves a new version; your original stays as it is.</p>}
      <p className="fx-dc-size">{check.size.line}</p>
      {growing && <p className="fx-dc-note"><Spinner label={growth.status_detail || 'Writing examples…'} /></p>}
      {waiting > 0 && (
        <Callout tone="info" title={`${waiting} written example${waiting === 1 ? '' : 's'} wait for your review`}
          action={<button type="button" className="fx-btn fx-btn-primary fx-btn-sm" onClick={() => setGrowOpen(true)}>Review</button>}>
          Nothing trains on them until you accept them.
        </Callout>
      )}
      {!growing && !waiting && (
        <button type="button" className="fx-linkbtn is-left" onClick={() => { setSeed(null); setGrowOpen(true) }}>
          <Sparkles width={15} height={15} aria-hidden="true" />Write more examples like these
        </button>
      )}

      <FindingsSheet open={open} onClose={() => setOpen(false)} check={check} api={api} maxSeqLen={maxSeqLen} baseModel={baseModel}
        onVersion={onVersion} onSetting={onSetting}
        onGrow={(rows) => { setOpen(false); setSeed(rows); setGrowOpen(true) }} />
      <GrowSheet open={growOpen} onClose={() => { setGrowOpen(false); load() }} api={api} datasetId={datasetId} seed={seed}
        onVersion={(id) => { setGrowOpen(false); onVersion?.(id) }} />
    </section>
  )
}

// ---------------------------------------------------------------- findings

function Rows({ finding }) {
  const ex = finding.examples || []
  if (!ex.length) return null
  const one = (r, i) => (
    <div key={i} className="fx-dc-ex">
      {r.note && <span className="fx-dc-ex-note">{r.note}</span>}
      <div className="fx-bubble is-user">{r.prompt}</div>
      <div className="fx-bubble is-assistant">{r.answer}</div>
    </div>
  )
  return (
    <details className="fx-dc-rows">
      <summary>{finding.code === 'contradiction' ? 'Compare the answers' : 'Show the rows'}</summary>
      {ex.map((e, i) => {
        if (e.rows) {
          return (
            <div key={i} className="fx-dc-group">
              <span className="fx-dc-ex-note">{finding.code === 'contradiction' ? `Question ${i + 1}: ${e.rows.length} answers` : `${e.rows.length} copies`}</span>
              <div className="fx-bubble is-user">{e.rows[0].prompt}</div>
              {e.rows.map((r, k) => <div key={k} className="fx-bubble is-assistant"><b>{finding.code === 'contradiction' ? `Answer ${k + 1}${k === e.rows.length - 1 ? ' (later in the file)' : ''}: ` : ''}</b>{r.answer}</div>)}
            </div>
          )
        }
        if (e.held_out) {
          return (
            <div key={i} className="fx-dc-group">
              <span className="fx-dc-ex-note">Held out</span><div className="fx-bubble is-user">{e.held_out.prompt}</div>
              <span className="fx-dc-ex-note">Training</span><div className="fx-bubble is-user">{e.training.prompt}</div>
            </div>
          )
        }
        return one(e, i)
      })}
      {finding.rows > ex.length && finding.code !== 'contradiction' && finding.code !== 'duplicate' && <p className="fx-small">Showing {ex.length} of {finding.rows}.</p>}
    </details>
  )
}

function FindingsSheet({ open, onClose, check, api, maxSeqLen, baseModel, onVersion, onSetting, onGrow }) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [done, setDone] = useState(null)

  async function act(finding, fix) {
    setError('')
    if (fix.kind === 'setting') {
      if (onSetting) { onSetting({ max_seq_len: fix.value }); setDone({ text: `Longest example set to ${fix.value.toLocaleString()}.` }) }
      return
    }
    if (fix.kind === 'grow') {
      onGrow((finding.examples || []).map((e) => e.i).filter((i) => Number.isInteger(i)))
      return
    }
    setBusy(fix.id)
    try {
      const out = await api.doctorFix(check.dataset_id, { fix: fix.id, max_seq_len: maxSeqLen, base_model: baseModel })
      window.mobius?.signal?.('item_created', { type: 'dataset_version' })
      setDone({ text: `${out.change}. Saved as “${out.dataset.name}”; the original is unchanged.`, id: out.dataset.id })
      onVersion?.(out.dataset.id)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy('')
    }
  }

  // After a fix the caller switches to the new version; until its check arrives these findings belong to the old one.
  const stale = !!done?.id && done.id !== check.dataset_id
  return (
    <Sheet open={open} title="Data check" onClose={() => { setDone(null); setError(''); onClose() }} wide>
      {done && <Callout tone="ok" title="Fixed">{done.text}</Callout>}
      {error && <Problem text={error} title="That fix didn’t work" />}
      <p className="fx-small">{check.dataset_name}: {check.counts.train} to train on · {check.counts.eval} held out. Every fix saves a new version, so nothing is lost.</p>
      <ul className="fx-dc-list">
        {check.findings.map((f) => (
          <li key={f.code} className={`fx-dc-item is-${TONE[f.severity]}`}>
            <div className="fx-between">
              <strong className="fx-dc-title">{f.title}</strong>
              <span className={`fx-badge ${f.severity === 'info' ? '' : 'is-warn'}`}>{SEVERITY_WORD[f.severity]}</span>
            </div>
            <p className="fx-p">{f.line}</p>
            <Rows finding={f} />
            {f.fixes.length > 0 && (
              <div className="fx-row">
                {f.fixes.map((fix, k) => {
                  const unavailable = fix.kind === 'setting' && !onSetting
                  return unavailable
                    ? <span key={fix.id} className="fx-small">Set “Longest example” to {fix.value.toLocaleString()} in the Settings step.</span>
                    : (
                      <button key={fix.id} type="button" className={`fx-btn fx-btn-sm ${k === 0 ? 'fx-btn-primary' : 'fx-btn-secondary'}`}
                        disabled={!!busy || stale} onClick={() => act(f, fix)}>
                        {busy === fix.id ? <Spinner label="Saving…" /> : fix.label}
                      </button>
                    )
                })}
              </div>
            )}
          </li>
        ))}
      </ul>
      {check.changes?.length > 0 && (
        <details className="fx-raw"><summary>What changed in this version</summary>
          {check.changes.map((c, i) => <p key={i}>{c.text}</p>)}
        </details>
      )}
    </Sheet>
  )
}

// ---------------------------------------------------------------- write more examples

function GrowSheet({ open, onClose, api, datasetId, seed, onVersion }) {
  const [job, setJob] = useState(undefined)
  const [n, setN] = useState(5)
  const [est, setEst] = useState(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(null)

  const loadJob = useCallback(async () => {
    try { const out = await api.growJob(datasetId); setJob(out.job); return out.job } catch (e) { setError(e.message); return null }
  }, [api, datasetId])
  useEffect(() => { if (open) { setError(''); loadJob() } }, [open, loadJob])
  const showForm = open && job !== undefined && (!job || ['applied', 'cancelled', 'stopped', 'failed'].includes(job.status))
  useEffect(() => {
    if (!showForm) return undefined
    let live = true
    setEst(null)
    api.growEstimate(datasetId, { n, seed_rows: seed || undefined }).then((out) => { if (live) setEst(out) }).catch((e) => live && setError(e.message))
    return () => { live = false }
  }, [showForm, n, seed, api, datasetId])
  useVisibleInterval(loadJob, 6000, open && ACTIVE_JOB.has(job?.status))

  async function call(label, fn) {
    setBusy(label); setError('')
    try { return await fn() } catch (e) { setError(e.message); return null } finally { setBusy('') }
  }
  const start = () => call('start', async () => {
    const out = await api.growStart(datasetId, { n, seed_rows: seed || undefined })
    window.mobius?.signal?.('item_created', { type: 'example_batch' })
    setJob(out.job)
  })
  const review = (actions) => call('review', async () => { const out = await api.growReview(job.id, actions); setJob(out.job); setEditing(null) })
  const apply = () => call('apply', async () => { const out = await api.growApply(job.id); onVersion?.(out.dataset.id) })
  const cancel = () => call('cancel', async () => { const out = await api.growCancel(job.id); setJob(out.job) })

  let body
  if (job === undefined) body = <Spinner label="Loading…" />
  else if (showForm) {
    body = (
      <>
        <p className="fx-p">{est?.teacher_label || 'GLM 5.3 Flash'} writes new examples in the style of yours{seed?.length ? ' (based on the thin group you picked)' : ''}. They wait here for you to accept, edit or reject; nothing trains on them before that.</p>
        {job?.status === 'applied' && <Callout tone="ok">The last batch was added as a new version.</Callout>}
        {job && ['stopped', 'failed'].includes(job.status) && <Problem text={job.status_detail} title="The last batch didn’t finish" />}
        <div className="fx-field">
          <span className="fx-label" id="fx-grow-n">How many</span>
          <div className="fx-seg" role="group" aria-labelledby="fx-grow-n">
            {[5, 10, 20].map((k) => <button key={k} type="button" aria-pressed={n === k} onClick={() => setN(k)}>{k}</button>)}
          </div>
        </div>
        <div className="fx-cost" aria-live="polite">
          {est ? <>
            <strong>about {fmtUsd(est.cost_usd)}</strong>
            <span className="fx-small">At most {fmtUsd(est.worst_case_cost_usd)} (a hard limit), billed per token to your Fireworks account.</span>
          </> : <Spinner label="Working out the cost…" />}
        </div>
        {est?.note && <p className="fx-small">{est.note}</p>}
        <div className="fx-sheet-actions">
          <button type="button" className="fx-btn fx-btn-secondary" onClick={onClose}>Not now</button>
          <button type="button" className="fx-btn fx-btn-strong" disabled={!est || !!busy} onClick={start}>
            {busy === 'start' ? <Spinner label="Starting…" /> : `Write ${n} examples`}
          </button>
        </div>
      </>
    )
  } else if (ACTIVE_JOB.has(job.status)) {
    body = (
      <>
        <Spinner label={job.status_detail || 'Writing…'} />
        <p className="fx-small">Writing runs in the background (checked once a minute); you can close this. Spent so far {fmtUsd(job.spent_usd)} of at most {fmtUsd(job.max_cost_usd)}.</p>
        <div className="fx-sheet-actions">
          <button type="button" className="fx-btn fx-btn-secondary" disabled={!!busy} onClick={cancel}>Cancel</button>
          <button type="button" className="fx-btn fx-btn-primary" onClick={onClose}>Close</button>
        </div>
      </>
    )
  } else {
    const c = job.counts
    body = (
      <>
        <p className="fx-small">{job.status_detail} Cost {fmtUsd(job.spent_usd)}.</p>
        <div className="fx-row">
          <span className="fx-badge is-ok">{c.accepted} accepted</span>
          <span className="fx-badge">{c.pending} to review</span>
          {c.rejected > 0 && <span className="fx-badge">{c.rejected} rejected</span>}
        </div>
        {c.pending - c.flagged > 0 && (
          <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" disabled={!!busy} onClick={() => review([{ action: 'accept_clean' }])}>
            Accept the {c.pending - c.flagged} without warnings
          </button>
        )}
        <ul className="fx-dc-list">
          {job.rows.map((r) => {
            const q = r.messages.find((m) => m.role === 'user')?.content || ''
            const a = r.messages[r.messages.length - 1].content
            const isEditing = editing?.id === r.id
            return (
              <li key={r.id} className={`fx-dc-item is-${r.status === 'accepted' ? 'ok' : r.status === 'rejected' ? 'muted' : r.flags.length ? 'warn' : 'info'}`}>
                {r.flags.map((f) => <span key={f.code} className="fx-badge is-warn">{f.label}</span>)}
                {isEditing ? (
                  <>
                    <label className="fx-label" htmlFor={`q-${r.id}`}>Question</label>
                    <textarea id={`q-${r.id}`} className="fx-textarea is-short" value={editing.prompt} onChange={(e) => setEditing({ ...editing, prompt: e.target.value })} />
                    <label className="fx-label" htmlFor={`a-${r.id}`}>Answer</label>
                    <textarea id={`a-${r.id}`} className="fx-textarea is-short" value={editing.answer} onChange={(e) => setEditing({ ...editing, answer: e.target.value })} />
                    <div className="fx-row">
                      <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" onClick={() => setEditing(null)}>Cancel</button>
                      <button type="button" className="fx-btn fx-btn-primary fx-btn-sm" disabled={!!busy || !editing.prompt.trim() || !editing.answer.trim()}
                        onClick={() => review([{ row_id: r.id, action: 'edit', prompt: editing.prompt, answer: editing.answer }])}>Save and accept</button>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="fx-chat">
                      <div className="fx-bubble is-user">{q}</div>
                      <div className="fx-bubble is-assistant">{a}</div>
                    </div>
                    <div className="fx-row">
                      <span className="fx-small fx-grow">{r.status === 'pending' ? 'Not reviewed' : r.status === 'accepted' ? (r.edited ? 'Edited and accepted' : 'Accepted') : 'Rejected'}</span>
                      {r.status !== 'rejected' && <button type="button" className="fx-btn fx-btn-ghost fx-btn-sm" disabled={!!busy} onClick={() => review([{ row_id: r.id, action: 'reject' }])}>Reject</button>}
                      <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" disabled={!!busy} onClick={() => setEditing({ id: r.id, prompt: q, answer: a })}>Edit</button>
                      {r.status !== 'accepted' && <button type="button" className="fx-btn fx-btn-primary fx-btn-sm" disabled={!!busy} onClick={() => review([{ row_id: r.id, action: 'accept' }])}>Accept</button>}
                    </div>
                  </>
                )}
              </li>
            )
          })}
        </ul>
        <div className="fx-sheet-actions">
          <button type="button" className="fx-btn fx-btn-secondary" onClick={onClose}>Later</button>
          <button type="button" className="fx-btn fx-btn-strong" disabled={!c.accepted || !!busy} onClick={apply}>
            {busy === 'apply' ? <Spinner label="Saving…" /> : `Add ${c.accepted} to a new version`}
          </button>
        </div>
      </>
    )
  }

  return (
    <Sheet open={open} title="Write more examples" onClose={onClose} wide>
      {error && <Problem text={error} title="That didn’t work" />}
      {body}
    </Sheet>
  )
}

// One-line status for dataset lists (state.datasets[].check).
export function CheckLine({ check }) {
  if (!check) return null
  const tone = check.blocking ? 'bad' : check.ok ? 'ok' : 'warn'
  return <span className={`fx-dc-chip is-${tone}`}><i aria-hidden="true" />{check.ok ? 'Data check: no problems' : check.headline}</span>
}
