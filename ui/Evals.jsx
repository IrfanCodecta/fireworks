import { useCallback, useEffect, useState } from 'react'
import { ChevronRight, Stop } from '@openai/apps-sdk-ui/components/Icon'
import { Callout, Kv, Problem, Sheet, Spinner, StatusChip, TopBar, Who, fmtTokens, fmtUsd, fmtWhen, shortModel, useAsync } from './common.jsx'

export const EVAL_ACTIVE = new Set(['queued', 'generating', 'judging'])
export const EVAL_STATUS = {
  queued: ['wait', 'Queued'], generating: ['live', 'Asking both models'], judging: ['live', 'Judging'],
  completed: ['ok', 'Done'], stopped: ['muted', 'Stopped'], capped: ['wait', 'Hit spending cap'],
  out_of_credit: ['bad', 'Fireworks balance empty'], failed: ['bad', 'Failed'],
}
const LEVEL = {
  better: ['ok', 'Better'], probably_better: ['ok', 'Probably better'], no_difference: ['muted', 'No clear difference'],
  probably_worse: ['bad', 'Probably worse'], worse: ['bad', 'Worse'], insufficient: ['muted', 'Too few examples'],
}

function promptText(p) {
  if (typeof p === 'string') return p
  if (Array.isArray(p)) return [...p].reverse().find((m) => m.role === 'user')?.content || ''
  return ''
}

// ---------------------------------------------------------------- run page panel

// Run page: the latest verdict in one line, and one button to score again.
export function ScorePanel({ api, run, go }) {
  const [list, setList] = useState(null)
  const [missing, setMissing] = useState(false)
  const [open, setOpen] = useState(false)
  const load = useCallback(async () => {
    try { setList((await api.evList(run.id)).evals || []) } catch (e) { if (e.status === 404) setMissing(true); else setList([]) }
  }, [api, run.id])
  useEffect(() => { load() }, [load])
  const latest = (list || [])[0]
  const running = latest && EVAL_ACTIVE.has(latest.status)
  useEffect(() => {
    if (!running) return undefined
    const t = setInterval(load, 6000)
    return () => clearInterval(t)
  }, [running, load])
  if (missing) return null
  return (
    <section className="fx-panel" aria-labelledby="fx-ev-h">
      <div className="fx-between">
        <h2 className="fx-h3" id="fx-ev-h">Score it</h2>
        <button type="button" className="fx-btn fx-btn-secondary fx-btn-sm" disabled={running} onClick={() => setOpen(true)}>{latest ? 'Score again' : 'Score it'}</button>
      </div>
      {list === null ? <Spinner label="Loading…" /> : !latest ? (
        <p className="fx-p">A judge model compares base and tuned answers on examples the model never trained on, and says plainly whether tuning helped. Small cost, capped.</p>
      ) : (
        <button type="button" className="fx-verdict" onClick={() => go({ name: 'eval', id: latest.id })}>
          {latest.verdict?.level && !running ? <StatusChip map={LEVEL} status={latest.verdict.level} /> : <StatusChip map={EVAL_STATUS} status={latest.status} />}
          <span className="fx-verdict-line">{running ? 'Scoring… open to watch' : latest.verdict?.line || latest.label}</span>
          <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
        </button>
      )}
      {(list || []).length > 1 && (
        <details className="fx-raw">
          <summary>Earlier scores ({list.length - 1})</summary>
          <div className="fx-list" style={{ background: 'var(--surface-2, var(--surface))', marginTop: 8 }}>
            {list.slice(1).map((e) => (
              <button key={e.id} type="button" className="fx-run" onClick={() => go({ name: 'eval', id: e.id })}>
                <div className="fx-run-main">
                  <span className="fx-run-title">{e.verdict?.line || e.label}</span>
                  <span className="fx-run-meta"><span>{e.config?.rubric?.name}</span><span>{fmtUsd(e.spend?.cost_usd)}</span><span>{fmtWhen(e.created_at)}</span></span>
                </div>
              </button>
            ))}
          </div>
        </details>
      )}
      <StartEval open={open} onClose={() => setOpen(false)} api={api} body={{ run_id: run.id }} onStarted={(ev) => { setOpen(false); load(); go({ name: 'eval', id: ev.id }) }} />
    </section>
  )
}

function StartEval({ open, onClose, api, body, onStarted }) {
  const [rubrics, setRubrics] = useState(null)
  const [rubric, setRubric] = useState('general')
  const [count, setCount] = useState(20)
  const [est, setEst] = useState(null)
  const [cap, setCap] = useState('')
  const load = useAsync()
  const start = useAsync()

  useEffect(() => {
    if (!open || rubrics) return
    load.run(async () => {
      const r = await api.evRubrics()
      setRubrics(r.rubrics || [])
      if (!(r.rubrics || []).some((x) => x.id === rubric) && r.rubrics?.[0]) setRubric(r.rubrics[0].id)
    })
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open) return undefined
    let live = true
    setEst(null)
    load.run(async () => {
      const out = await api.evEstimate({ ...body, rubric, max_examples: count })
      if (!live) return
      setEst(out)
      setCap((Math.ceil((out.estimate?.worst?.cost_usd || 0.01) * 100) / 100).toFixed(2))
    })
    return () => { live = false }
  }, [open, rubric, count]) // eslint-disable-line react-hooks/exhaustive-deps

  const capNum = Number(cap)
  const likely = est?.estimate?.likely?.cost_usd || 0
  const capOk = Number.isFinite(capNum) && capNum > 0 && capNum >= likely

  async function go_() {
    const out = await start.run(() => api.evStart({ ...body, rubric, max_examples: count, max_cost_usd: capNum }))
    if (out) { window.mobius?.signal?.('item_created', { type: 'eval' }); onStarted(out) }
  }

  const picked = (rubrics || []).find((r) => r.id === rubric)
  return (
    <Sheet open={open} title="Measure quality" onClose={onClose}
      actions={(close) => <>
        <button type="button" className="fx-btn fx-btn-secondary" onClick={close}>Cancel</button>
        <button type="button" className="fx-btn fx-btn-strong" disabled={!est || !capOk || start.busy} onClick={go_}>{start.busy ? 'Starting…' : 'Start'}</button>
      </>}>
      <div className="fx-field">
        <label className="fx-label" htmlFor="fx-rubric">What matters for this model</label>
        <select id="fx-rubric" className="fx-select" value={rubric} onChange={(e) => setRubric(e.target.value)} disabled={!rubrics}>
          {(rubrics || [{ id: rubric, name: 'Loading…' }]).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </select>
        {picked?.description && <p className="fx-help">{picked.description}</p>}
      </div>
      <div className="fx-field">
        <span className="fx-label" id="fx-evn">How many held-out examples</span>
        <div className="fx-seg" role="group" aria-labelledby="fx-evn">
          {[10, 20, 50].map((n) => <button key={n} type="button" aria-pressed={count === n} onClick={() => setCount(n)}>Up to {n}</button>)}
        </div>
        <p className="fx-help">20 or more gives a verdict you can trust.</p>
      </div>
      {load.error && <Problem text={load.error} title="Can’t measure this yet" />}
      {!est && !load.error && <Spinner label="Working out the cost…" />}
      {est && (
        <>
          <Kv rows={[
            ['Examples', `${est.estimate.examples}${est.leak_check?.dropped ? ` (${est.leak_check.dropped} dropped: also in training data)` : ''}`],
            ['Judge', shortModel(est.config?.judge_model) || 'none (automatic scores)'],
            ['Likely cost', fmtUsd(est.estimate.likely.cost_usd)],
            ['At most', fmtUsd(est.estimate.worst.cost_usd)],
          ]} />
          <div className="fx-field">
            <label className="fx-label" htmlFor="fx-evcap">Hard spending cap (USD)</label>
            <input id="fx-evcap" className={`fx-input${capOk ? '' : ' is-bad'}`} inputMode="decimal" value={cap} onChange={(e) => setCap(e.target.value.replace(/[^0-9.]/g, ''))} />
            <p className={capOk ? 'fx-help' : 'fx-err'}>{capOk ? 'It stops there and reports what finished. Billed to your Fireworks account.' : `At least ${fmtUsd(likely)}, the likely cost.`}</p>
          </div>
        </>
      )}
      {start.error && <Problem text={start.error} title="The check didn’t start" />}
    </Sheet>
  )
}

// ---------------------------------------------------------------- report page

function Bars({ rows, scale, fmt }) {
  const [lo, hi] = scale
  const pct = (v) => (Number.isFinite(v) ? Math.max(2, ((v - lo) / (hi - lo)) * 100) : 0)
  return (
    <div className="fx-evbars">
      <div className="fx-legend"><span><i style={{ background: 'var(--fx-series-1)' }} aria-hidden="true" />Base</span><span><i style={{ background: 'var(--fx-series-2)' }} aria-hidden="true" />Tuned</span></div>
      {rows.map((r) => (
        <div key={r.id || r.name} className="fx-evbar">
          <div className="fx-between"><span>{r.name}</span><span className="fx-small">{fmt(r.base)} → <strong style={{ color: 'var(--text)' }}>{fmt(r.tuned)}</strong></span></div>
          <div className="fx-evbar-track"><i style={{ width: `${pct(r.base)}%`, background: 'var(--fx-series-1)' }} /></div>
          <div className="fx-evbar-track"><i style={{ width: `${pct(r.tuned)}%`, background: 'var(--fx-series-2)' }} /></div>
        </div>
      ))}
    </div>
  )
}

function Example({ ex }) {
  const out = { win: ['ok', 'Tuned won'], loss: ['bad', 'Base won'], tie: ['muted', 'Tie'] }
  return (
    <div className="fx-compare-row">
      <div className="fx-between">
        <div className="fx-bubble is-user" style={{ alignSelf: 'flex-start' }}>{promptText(ex.prompt)}</div>
        {ex.outcome && <StatusChip map={out} status={ex.outcome} />}
      </div>
      <div className="fx-compare-cols">
        {['base', 'tuned'].map((side) => (
          <div key={side} className={`fx-answer${side === 'tuned' ? ' is-tuned' : ''}`}>
            <small>{side === 'base' ? 'Base model' : 'Tuned model'}{ex[side]?.stop?.kind && ex[side].stop.kind !== 'ok' ? ` · ${ex[side].stop.kind.replace('_', ' ')}` : ''}</small>
            <p>{ex[side]?.text || ex[side]?.error || '—'}</p>
          </div>
        ))}
      </div>
      {ex.reference && <div className="fx-small"><b>Expected:</b> {ex.reference}</div>}
      {ex.judge?.reasons?.[0] && <div className="fx-small"><b>Judge:</b> {ex.judge.reasons[0]}</div>}
    </div>
  )
}

export default function EvalPage({ api, evalId, home, go }) {
  const [ev, setEv] = useState(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('worst')
  const [stopOpen, setStopOpen] = useState(false)
  const stop = useAsync()
  const load = useCallback(async () => {
    try { setEv(await api.evGet(evalId)); setError('') } catch (e) { setError(e.message) }
  }, [api, evalId])
  useEffect(() => { load() }, [load])
  const active = ev && EVAL_ACTIVE.has(ev.status)
  useEffect(() => {
    if (!active) return undefined
    let t = null
    const off = window.mobius?.onVisibilityChange?.((v) => { clearInterval(t); if (v) t = setInterval(load, 4000) })
    if (!off) t = setInterval(load, 4000)
    return () => { clearInterval(t); off?.() }
  }, [active, load])

  if (!ev) return <div className="fx-page"><TopBar title="Quality check" onBack={home} />{error ? <Problem text={error} /> : <Spinner label="Loading…" />}</div>

  const r = ev.report || {}
  const v = r.verdict || ev.verdict || {}
  const p = ev.progress || {}
  const [tone] = LEVEL[v.level] || ['muted']
  const examples = { worst: r.worst || [], best: r.best || [], all: r.examples || [] }
  const cfg = ev.config || {}
  return (
    <div className="fx-page is-wide">
      <TopBar title={ev.label} sub={`${cfg.rubric?.name || ''} · ${fmtWhen(ev.created_at)}`} onBack={home}
        right={<StatusChip map={EVAL_STATUS} status={ev.status} waiting={!!ev.waiting} />} />
      <div className="fx-small"><Who by={ev.by} /></div>

      {active && (
        <section className="fx-section">
          <div className="fx-between fx-small"><span>Answers {p.generated || 0} / {p.generate_total || 0}</span>{p.judge_total > 0 && <span>Judged {p.judged || 0} / {p.judge_total}</span>}</div>
          <div className="fx-bar is-big"><i style={{ width: `${Math.round((((p.generated || 0) + (p.judged || 0)) / Math.max(1, (p.generate_total || 0) + (p.judge_total || 0))) * 100)}%` }} /></div>
          <button type="button" className="fx-btn fx-btn-danger" onClick={() => setStopOpen(true)} disabled={ev.stop_requested}><Stop width={16} height={16} aria-hidden="true" />{ev.stop_requested ? 'Stopping…' : 'Stop'}</button>
        </section>
      )}
      {ev.status === 'out_of_credit' && <Problem text="Fireworks balance is empty (402 insufficient credit)" />}
      {ev.status === 'failed' && <Problem text={ev.error} title="The check failed" />}
      {ev.waiting && <Callout tone="warn">{ev.waiting}</Callout>}

      {v.line && (
        <section className={`fx-callout is-${tone === 'muted' ? 'info' : tone}`} style={{ padding: 18 }}>
          <div className="fx-callout-main">
            <strong style={{ fontSize: 18 }}>{(LEVEL[v.level] || [, v.level])[1]}</strong>
            <span>{v.line}</span>
            {v.ship_ready && <span className="fx-small">Good enough to use: it wins and stops cleanly.</span>}
          </div>
          <div className="fx-stats" style={{ gridTemplateColumns: 'repeat(3, minmax(64px, 1fr))', flex: '1 1 220px' }}>
            <div className="fx-stat"><small>Won</small><strong>{v.wins ?? '—'}</strong></div>
            <div className="fx-stat"><small>Tied</small><strong>{v.ties ?? '—'}</strong></div>
            <div className="fx-stat"><small>Lost</small><strong>{v.losses ?? '—'}</strong></div>
          </div>
        </section>
      )}
      {(v.warnings || []).map((w, i) => <Callout key={i} tone="warn">{w.text}</Callout>)}

      {(r.criteria || []).length > 0 && (
        <section className="fx-panel"><h2 className="fx-h3">Judge scores (1–5)</h2><Bars rows={r.criteria} scale={[1, 5]} fmt={(x) => (Number.isFinite(x) ? x.toFixed(1) : '—')} /></section>
      )}
      {(r.automatic || []).length > 0 && (
        <section className="fx-panel"><h2 className="fx-h3">Automatic scores</h2><Bars rows={r.automatic} scale={[0, 1]} fmt={(x) => (Number.isFinite(x) ? `${Math.round(x * 100)}%` : '—')} /></section>
      )}
      {r.stops && (
        <section className="fx-panel">
          <h2 className="fx-h3">Stops at the end of its answer</h2>
          <div className="fx-stats">
            {['base', 'tuned'].map((s) => {
              const x = r.stops[s] || {}
              return (
                <div key={s} className="fx-stat">
                  <small>{s === 'base' ? 'Base' : 'Tuned'}</small>
                  <strong>{x.ok ?? 0} of {x.n ?? 0}</strong>
                  <span className="fx-small">{[x.run_on && `${x.run_on} kept talking`, x.truncated && `${x.truncated} cut off`, x.no_answer && `${x.no_answer} empty`].filter(Boolean).join(' · ') || 'all clean'}</span>
                </div>
              )
            })}
            {r.latency && ['base', 'tuned'].map((s) => (
              <div key={`l${s}`} className="fx-stat"><small>{s === 'base' ? 'Base' : 'Tuned'} speed (median)</small><strong>{r.latency[s]?.p50_s?.toFixed(1) ?? '—'} s</strong>
                <span className="fx-small">{fmtTokens(r.usage?.[s]?.mean_completion_tokens)} tokens per answer</span></div>
            ))}
          </div>
        </section>
      )}
      {(examples.worst.length + examples.best.length + examples.all.length) > 0 && (
        <section className="fx-panel">
          <div className="fx-seg" role="tablist" aria-label="Examples">
            <button type="button" role="tab" aria-selected={tab === 'worst'} onClick={() => setTab('worst')}>Where it lost ({examples.worst.length})</button>
            <button type="button" role="tab" aria-selected={tab === 'best'} onClick={() => setTab('best')}>Where it won ({examples.best.length})</button>
            <button type="button" role="tab" aria-selected={tab === 'all'} onClick={() => setTab('all')}>All ({examples.all.length})</button>
          </div>
          <div className="fx-compare">{examples[tab].length ? examples[tab].map((ex, i) => <Example key={`${tab}${i}`} ex={ex} />) : <p className="fx-p">None.</p>}</div>
        </section>
      )}
      <details className="fx-panel">
        <summary className="fx-h3" style={{ cursor: 'pointer' }}>Record of this check</summary>
        <Kv rows={[
          ['Base model', <span key="b" className="fx-mono">{cfg.base_model}</span>],
          ['Tuned model', <span key="t" className="fx-mono">{cfg.tuned_model}</span>],
          cfg.judge_model && ['Judge', <span key="j" className="fx-mono">{cfg.judge_model}</span>],
          ['Examples from', cfg.source],
          cfg.dataset_sha256 && ['Dataset SHA-256', <span key="h" className="fx-mono">{cfg.dataset_sha256}</span>],
          ['Answer length cap', `${cfg.max_tokens} tokens · temperature ${cfg.temperature}`],
          ['Spent', `${fmtUsd(ev.spend?.cost_usd)} of ${fmtUsd(ev.max_cost_usd)} cap · ${ev.spend?.calls || 0} calls`],
          ev.leak_check && ['Leak check', `${ev.leak_check.dropped} example(s) dropped because they were also in training`],
        ]} />
        <ul className="fx-events">{[...(ev.events || [])].reverse().map((e, i) => <li key={i} className={`is-${e.level}`}><time>{new Date(e.t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</time><span>{e.text}</span></li>)}</ul>
      </details>
      <Sheet open={stopOpen} title="Stop this check?" onClose={() => setStopOpen(false)}
        actions={(close) => <>
          <button type="button" className="fx-btn fx-btn-secondary" onClick={close}>Keep going</button>
          <button type="button" className="fx-btn fx-btn-danger-fill" disabled={stop.busy} onClick={async () => { if (await stop.run(() => api.evStop(ev.id))) { setStopOpen(false); load() } }}>Stop</button>
        </>}>
        <p className="fx-p">Calls in flight finish, then the report covers what was done.</p>
        {stop.error && <p className="fx-err">{stop.error}</p>}
      </Sheet>
    </div>
  )
}
