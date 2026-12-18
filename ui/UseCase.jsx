import { useCallback, useEffect, useState } from 'react'
import { Check, FileUpload, Globe, Trash, X } from '@openai/apps-sdk-ui/components/Icon'
import { Callout, Kv, Problem, Sheet, Spinner, StatusChip, TopBar, Who, fmtUsd, fmtWhen, useAsync } from './common.jsx'

export const JOB_ACTIVE = new Set(['ingesting', 'generating', 'checking'])
export const JOB_STATUS = {
  ingesting: ['live', 'Reading sources'], ready: ['wait', 'Ready to write'], generating: ['live', 'Writing examples'],
  checking: ['live', 'Checking'], review: ['wait', 'Needs your review'], exported: ['ok', 'Dataset ready'],
  failed: ['bad', 'Failed'], cancelled: ['muted', 'Cancelled'],
}
const PHASES = [['Read', ['ingesting']], ['Plan', ['ready']], ['Write', ['generating']], ['Check', ['checking']], ['Review', ['review']], ['Dataset', ['exported']]]
const FILE_TYPES = '.txt,.md,.html,.htm,.docx'

function readFile(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader()
    r.onerror = () => reject(new Error(`Could not read ${file.name}.`))
    if (/\.docx$/i.test(file.name)) {
      r.onload = () => resolve({ name: file.name, data_base64: String(r.result).split(',')[1] || '' })
      r.readAsDataURL(file)
    } else {
      r.onload = () => resolve({ name: file.name, text: String(r.result) })
      r.readAsText(file)
    }
  })
}

// ---------------------------------------------------------------- home cards

export function useUseCases(api) {
  const [data, setData] = useState({ templates: null, jobs: [], available: true })
  const load = useCallback(async () => {
    try {
      const [t, j] = await Promise.all([api.ucTemplates(), api.ucJobs()])
      setData({ templates: t.templates || [], jobs: j.jobs || [], available: true })
    } catch (e) {
      setData({ templates: [], jobs: [], available: e.status !== 404 })
    }
  }, [api])
  useEffect(() => { load() }, [load])
  return data
}

// ---------------------------------------------------------------- new job

export function UseCaseNew({ api, preset, go, home }) {
  const [templates, setTemplates] = useState(null)
  const [tplId, setTplId] = useState(preset?.template || null)
  const [brief, setBrief] = useState({})
  const [url, setUrl] = useState('')
  const [text, setText] = useState('')
  const [files, setFiles] = useState([])
  const [examples, setExamples] = useState('')
  const [rows, setRows] = useState({})
  const act = useAsync()
  const load = useAsync()

  useEffect(() => { load.run(async () => setTemplates((await api.ucTemplates()).templates || [])) }, [api]) // eslint-disable-line react-hooks/exhaustive-deps
  const tpl = (templates || []).find((t) => t.id === tplId)
  const missing = tpl ? tpl.fields.filter((f) => f.required && !String(brief[f.key] || '').trim()).map((f) => f.label) : []
  const hasSource = url.trim() || text.trim() || files.length
  const ok = tpl && !missing.length && hasSource

  async function addFiles(list) {
    const picked = [...(list || [])].slice(0, 20)
    const big = picked.find((f) => f.size > 10 * 1024 * 1024)
    if (big) { act.setError(`${big.name} is larger than 10 MB.`); return }
    try { const read = await Promise.all(picked.map(readFile)); setFiles((f) => [...f, ...read].slice(0, 50)) } catch (e) { act.setError(e.message) }
  }

  async function create() {
    const d = tpl.defaults || {}
    const body = {
      template_id: tpl.id, brief,
      urls: url.trim() ? [url.trim()] : [],
      texts: text.trim() ? [{ title: 'Pasted text', text }] : [],
      files,
      examples: examples.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean),
      settings: { train_rows: Number(rows.train ?? d.default_train_rows), eval_rows: Number(rows.eval ?? d.default_eval_rows) },
    }
    const job = await act.run(() => api.ucCreate(body))
    if (job) { window.mobius?.signal?.('item_created', { type: 'usecase_job' }); go({ name: 'job', id: job.id }) }
  }

  if (!templates) return <div className="fx-page"><TopBar title="Train from your company’s material" onBack={home} />{load.error ? <Problem text={load.error} /> : <Spinner label="Loading…" />}</div>

  if (!tpl) {
    return (
      <div className="fx-page">
        <TopBar title="Train from your company’s material" onBack={home} />
        <div className="fx-section"><h2 className="fx-q">What should the bot do?</h2>
          <p className="fx-p">Fireworks Lab reads your website or documents, writes practice questions and answers grounded in them, lets you review them, and turns them into a training set.</p></div>
        <div className="fx-picks">
          {templates.map((t) => (
            <button key={t.id} type="button" className="fx-pick" onClick={() => setTplId(t.id)}>
              <span className="fx-pick-main"><span className="fx-pick-title">{t.name}</span><span className="fx-small">{t.purpose}</span></span>
            </button>
          ))}
        </div>
      </div>
    )
  }

  const d = tpl.defaults || {}
  return (
    <div className="fx-page">
      <TopBar title={tpl.name} sub="Step 1 of 3: tell it about the job" onBack={() => (preset?.template ? home() : setTplId(null))} />
      <p className="fx-p">{tpl.purpose}</p>
      <section className="fx-panel">
        <h2 className="fx-h3">About the organisation</h2>
        {tpl.fields.map((f) => (
          <div key={f.key} className="fx-field">
            <label className="fx-label" htmlFor={`fx-f-${f.key}`}>{f.label}{f.required ? '' : ' (optional)'}</label>
            {['extra_rules', 'schema_fields', 'routes', 'scope'].includes(f.key) ? (
              <textarea id={`fx-f-${f.key}`} className="fx-textarea" style={{ minHeight: 90, fontFamily: 'var(--font)', fontSize: 15 }} value={brief[f.key] || ''}
                placeholder={f.hint || f.default || ''} onChange={(e) => setBrief({ ...brief, [f.key]: e.target.value })} />
            ) : (
              <input id={`fx-f-${f.key}`} className="fx-input" value={brief[f.key] || ''} placeholder={f.hint || f.default || ''}
                onChange={(e) => setBrief({ ...brief, [f.key]: e.target.value })} />
            )}
          </div>
        ))}
      </section>
      <section className="fx-panel">
        <h2 className="fx-h3">Where it learns from</h2>
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-url"><Globe width={15} height={15} aria-hidden="true" /> Website address</label>
          <input id="fx-url" className="fx-input" type="url" inputMode="url" autoComplete="url" placeholder="example.org" value={url} onChange={(e) => setUrl(e.target.value)} />
          <p className="fx-help">Reads up to 15 pages of that site only. Sites that need JavaScript to show text come back nearly empty: paste the text instead.</p>
        </div>
        <label className="fx-drop" style={{ minHeight: 100 }}>
          <FileUpload width={22} height={22} aria-hidden="true" />
          <strong>Add documents</strong>
          <span>.txt, .md, .html or .docx, up to 10 MB each. For PDFs, paste the text.</span>
          <input type="file" multiple accept={FILE_TYPES} onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />
        </label>
        {files.length > 0 && (
          <ul className="fx-errors">{files.map((f, i) => (
            <li key={i}><span className="fx-grow">{f.name}</span>
              <button type="button" className="fx-btn fx-btn-icon" style={{ height: 32, minHeight: 32 }} aria-label={`Remove ${f.name}`} onClick={() => setFiles(files.filter((_, j) => j !== i))}><X width={16} height={16} aria-hidden="true" /></button></li>
          ))}</ul>
        )}
        <div className="fx-field">
          <label className="fx-label" htmlFor="fx-text">Or paste text (FAQs, policies, programme pages)</label>
          <textarea id="fx-text" className="fx-textarea" style={{ fontFamily: 'var(--font)', fontSize: 15 }} value={text} onChange={(e) => setText(e.target.value)} />
        </div>
        <details className="fx-raw">
          <summary>Example conversations to copy the tone (optional)</summary>
          <div className="fx-field" style={{ marginTop: 8 }}>
            <textarea className="fx-textarea" aria-label="Example conversations" style={{ fontFamily: 'var(--font)', fontSize: 15 }} value={examples}
              placeholder="Paste real conversations written by people, separated by a blank line. Personal details are removed." onChange={(e) => setExamples(e.target.value)} />
          </div>
        </details>
      </section>
      <section className="fx-panel">
        <h2 className="fx-h3">How many examples</h2>
        <div className="fx-params" style={{ background: 'transparent' }}>
          <div className="fx-param"><label className="fx-label" htmlFor="fx-trn">To train on</label>
            <input id="fx-trn" className="fx-input fx-param-ctl" inputMode="numeric" value={rows.train ?? d.default_train_rows} onChange={(e) => setRows({ ...rows, train: e.target.value.replace(/\D/g, '') })} />
            <p className="fx-help">200 is a good start for one organisation.</p></div>
          <div className="fx-param"><label className="fx-label" htmlFor="fx-evr">To hold out for checking</label>
            <input id="fx-evr" className="fx-input fx-param-ctl" inputMode="numeric" value={rows.eval ?? d.default_eval_rows} onChange={(e) => setRows({ ...rows, eval: e.target.value.replace(/\D/g, '') })} />
            <p className="fx-help">Never trained on; used to measure whether the bot got better (at most 50).</p></div>
        </div>
      </section>
      {act.error && <Problem text={act.error} title="Couldn’t start" />}
      {!ok && <p className="fx-small" style={{ textAlign: 'center', margin: 0 }}>{missing.length ? `Fill in: ${missing.join(', ')}.` : 'Add a website, a document or pasted text.'}</p>}
      <div className="fx-foot">
        <button type="button" className="fx-btn fx-btn-strong" disabled={!ok || act.busy} onClick={create}>
          {act.busy ? <Spinner label="Reading…" /> : 'Read the sources (free)'}
        </button>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- job page

function RowCard({ row, onDecide, busy }) {
  const convo = (row.messages || []).filter((m) => m.role !== 'system')
  return (
    <div className="fx-panel" style={{ background: 'var(--surface-2, var(--surface))' }}>
      <div className="fx-badges">{(row.flags || []).map((f) => <span key={f.code} className="fx-badge is-warn">{f.label}</span>)}<span className="fx-badge">{row.split === 'eval' ? 'Held out' : 'Training'}</span></div>
      <div className="fx-chat">{convo.map((m, i) => <div key={i} className={`fx-bubble is-${m.role === 'assistant' ? 'assistant' : 'user'}`}>{m.content}</div>)}</div>
      {row.source_excerpt && <details className="fx-raw"><summary>Source passage</summary><p>{row.source_excerpt}</p></details>}
      <div className="fx-actions">
        <button type="button" className="fx-btn fx-btn-secondary" disabled={busy} onClick={() => onDecide('reject')}><X width={16} height={16} aria-hidden="true" />Reject</button>
        <button type="button" className="fx-btn fx-btn-primary" disabled={busy} onClick={() => onDecide('accept')}><Check width={16} height={16} aria-hidden="true" />Accept</button>
      </div>
    </div>
  )
}

export function UseCaseJob({ api, jobId, refresh, go, home }) {
  const [job, setJob] = useState(null)
  const [rows, setRows] = useState(null)
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(null)
  const act = useAsync()

  const load = useCallback(async () => {
    try {
      const j = await api.ucJob(jobId)
      setJob(j); setError('')
      if (j.status === 'review') setRows((await api.ucRows(jobId, { status: 'needs_review', limit: 20 })).rows || [])
    } catch (e) { setError(e.message) }
  }, [api, jobId])
  useEffect(() => { load() }, [load])
  const active = job && JOB_ACTIVE.has(job.status)
  useEffect(() => {
    if (!active) return undefined
    let t = null
    const off = window.mobius?.onVisibilityChange?.((v) => { clearInterval(t); if (v) t = setInterval(load, 5000) })
    if (!off) t = setInterval(load, 5000)
    return () => { clearInterval(t); off?.() }
  }, [active, load])

  if (!job) return <div className="fx-page"><TopBar title="Company bot" onBack={home} />{error ? <Problem text={error} /> : <Spinner label="Loading…" />}</div>

  const at = PHASES.findIndex(([, s]) => s.includes(job.status))
  const est = job.estimate || {}
  const g = job.progress?.generation || {}
  const genTotal = Object.values(g).reduce((a, b) => a + b, 0)
  const rv = job.review || {}
  const flags = Object.entries(rv.by_flag || {})

  async function decide(actions) { if (await act.run(() => api.ucReview(jobId, actions))) load() }
  async function doConfirm() {
    const c = confirm
    let out
    if (c === 'start') out = await act.run(() => api.ucStart(jobId))
    else if (c === 'cancel') out = await act.run(() => api.ucCancel(jobId))
    else if (c === 'delete') { out = await act.run(() => api.ucDelete(jobId)); if (out) { setConfirm(null); home(); return } }
    else if (c === 'export') out = await act.run(() => api.ucExport(jobId, { skip_unreviewed: (rv.needs_review || 0) > 0 }))
    if (out) { setConfirm(null); load(); refresh() }
  }

  return (
    <div className="fx-page">
      <TopBar title={job.name} sub={fmtWhen(job.created_at)} onBack={home} right={<StatusChip map={JOB_STATUS} status={job.status} />} />
      <div className="fx-small"><Who by={job.by} /></div>
      <ol className="fx-phase" aria-label="Steps">
        {PHASES.map(([label], i) => <li key={label} className={job.status === 'failed' && i === Math.max(0, at) ? 'is-bad' : i < at ? 'is-done' : i === at ? 'is-now' : ''}><span>{label}</span></li>)}
      </ol>
      {job.status_detail && <Callout tone={job.status === 'failed' ? 'bad' : 'info'}>{job.status_detail}</Callout>}
      {(job.source_errors || []).length > 0 && <Callout tone="warn" title="Some sources couldn’t be read">{job.source_errors.map((e) => `${e.source}: ${e.error}`).join(' · ')}</Callout>}

      {active && (
        <section className="fx-section">
          <div className="fx-between fx-small">
            <span>{job.status === 'ingesting' ? `${job.progress?.pages_read || 0} pages read` : `${g.done || 0} of ${genTotal} batches written`}</span>
            <span>{fmtUsd(job.usage?.cost_usd)} spent</span>
          </div>
          <div className={`fx-bar is-big${job.status !== 'generating' ? ' is-indeterminate' : ''}`}><i style={{ width: `${genTotal ? Math.round(((g.done || 0) / genTotal) * 100) : 0}%` }} /></div>
          {job.status !== 'checking' && <button type="button" className="fx-btn fx-btn-danger" onClick={() => setConfirm('cancel')}>Cancel</button>}
        </section>
      )}

      {job.can_start && (
        <section className="fx-panel">
          <h2 className="fx-h3">Write the examples</h2>
          <div className="fx-cost"><strong>{fmtUsd(est.cost_usd)}</strong><span className="fx-small">likely, at most {fmtUsd(est.worst_case_cost_usd)}. An open model on Fireworks writes them; billed to your Fireworks account.</span></div>
          <Kv rows={[
            ['Examples to write', est.rows_requested],
            ['Sources', job.sources ? `${job.sources.pages.length} page(s), ${job.sources.chunks} passages` : '—'],
            ['Then checked by', job.settings?.verify ? 'automatic checks and the writer model' : 'automatic checks'],
          ]} />
          <button type="button" className="fx-btn fx-btn-strong" onClick={() => setConfirm('start')}>Write the examples</button>
        </section>
      )}

      {['review', 'exported'].includes(job.status) && (
        <section className="fx-panel">
          <h2 className="fx-h3">Your training set</h2>
          <div className="fx-stats">
            <div className="fx-stat"><small>Accepted</small><strong>{rv.accepted || 0}</strong></div>
            <div className="fx-stat"><small>To review</small><strong>{rv.needs_review || 0}</strong></div>
            <div className="fx-stat"><small>Rejected</small><strong>{rv.rejected || 0}</strong></div>
            <div className="fx-stat"><small>Held out</small><strong>{rv.by_split?.eval || 0}</strong></div>
          </div>
          {job.dataset_id && !job.export_stale ? (
            <Callout tone="ok" title="Dataset created"
              action={<button type="button" className="fx-btn fx-btn-strong" onClick={() => go({ name: 'new', preset: { datasetId: job.dataset_id } })}>Train a model on it</button>}>
              Held-out rows stay held out, so the training run can show whether it really learned.
            </Callout>
          ) : (
            <button type="button" className="fx-btn fx-btn-strong" disabled={!(rv.accepted > 0)} onClick={() => setConfirm('export')}>
              {(rv.needs_review || 0) > 0 ? `Create dataset (leave out ${rv.needs_review} unreviewed)` : 'Create dataset'}
            </button>
          )}
        </section>
      )}

      {job.status === 'review' && flags.length > 0 && (
        <section className="fx-panel">
          <h2 className="fx-h3">Rows that need a look</h2>
          <p className="fx-p">Automatic checks flagged these. Accept or reject them one by one, or a whole group at once.</p>
          <div className="fx-list" style={{ background: 'transparent' }}>
            {flags.map(([code, n]) => (
              <div key={code} className="fx-run" style={{ cursor: 'default' }}>
                <div className="fx-run-main"><span className="fx-run-title" style={{ whiteSpace: 'normal' }}>{rv.flag_labels?.[code] || code}</span><span className="fx-run-meta">{n} row{n === 1 ? '' : 's'}</span></div>
                <button type="button" className="fx-btn fx-btn-secondary" disabled={act.busy} onClick={() => decide([{ action: 'reject', flag: code }])}>Reject all</button>
                <button type="button" className="fx-btn fx-btn-secondary" disabled={act.busy} onClick={() => decide([{ action: 'accept', flag: code }])}>Accept all</button>
              </div>
            ))}
          </div>
          {(rows || []).map((r) => <RowCard key={r.id} row={r} busy={act.busy} onDecide={(a) => decide([{ action: a, row_ids: [r.id] }])} />)}
        </section>
      )}
      {act.error && !confirm && <Problem text={act.error} />}

      {(job.samples || []).length > 0 && (
        <details className="fx-panel">
          <summary className="fx-h3" style={{ cursor: 'pointer' }}>A few accepted examples</summary>
          {job.samples.map((s) => <div key={s.id} className="fx-chat">{(s.messages || []).filter((m) => m.role !== 'system').map((m, i) => <div key={i} className={`fx-bubble is-${m.role === 'assistant' ? 'assistant' : 'user'}`}>{m.content}</div>)}</div>)}
        </details>
      )}

      <details className="fx-panel">
        <summary className="fx-h3" style={{ cursor: 'pointer' }}>Record of this job</summary>
        <Kv rows={[
          ['Use case', job.template_id],
          ['Spent', `${fmtUsd(job.usage?.cost_usd)} (${(job.usage?.total_tokens || 0).toLocaleString()} tokens)`],
          job.started_by && ['Writing started by', <Who key="s" by={job.started_by} verb="" />],
          ['System prompt', job.system_prompt],
        ]} />
        <ul className="fx-events">{[...(job.events || [])].reverse().map((e, i) => <li key={i} className={`is-${e.level || 'info'}`}><time>{new Date(e.t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</time><span>{e.text}</span></li>)}</ul>
        {!active && <button type="button" className="fx-btn fx-btn-danger" onClick={() => setConfirm('delete')}><Trash width={16} height={16} aria-hidden="true" />Delete this job</button>}
      </details>

      <Sheet open={!!confirm} onClose={() => { setConfirm(null); act.setError('') }}
        title={{ start: 'Write the examples?', cancel: 'Cancel this job?', delete: 'Delete this job?', export: 'Create the dataset?' }[confirm] || ''}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close} disabled={act.busy}>Not now</button>
          <button type="button" className={`fx-btn ${confirm === 'delete' || confirm === 'cancel' ? 'fx-btn-danger-fill' : 'fx-btn-strong'}`} onClick={doConfirm} disabled={act.busy}>
            {act.busy ? 'Working…' : { start: 'Start', cancel: 'Cancel job', delete: 'Delete', export: 'Create dataset' }[confirm]}
          </button>
        </>}>
        <p className="fx-p">
          {confirm === 'start' && `This bills your Fireworks account about ${fmtUsd(est.cost_usd)}, never more than ${fmtUsd(est.worst_case_cost_usd)}. It stops by itself at that cap.`}
          {confirm === 'cancel' && 'Rows written so far go to review; nothing more is spent.'}
          {confirm === 'delete' && 'The job, its sources and its rows are removed. A dataset you already created stays.'}
          {confirm === 'export' && `${rv.accepted || 0} accepted rows become a Fireworks Lab dataset.${rv.needs_review ? ` ${rv.needs_review} unreviewed rows are left out.` : ''}`}
        </p>
        {act.error && <p className="fx-err" role="alert">{act.error}</p>}
      </Sheet>
    </div>
  )
}
