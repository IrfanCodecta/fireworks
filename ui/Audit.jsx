import { useEffect, useMemo, useState } from 'react'
import { Kv, Problem, Spinner, TopBar, Who, fmtUsd, fmtWhen, shortModel } from './common.jsx'

const q = (s) => (s ? `“${s}”` : '')

// One plain sentence per recorded action.
export function describeAudit(a) {
  switch (a.action) {
    case 'dataset_created': return `Added dataset ${q(a.name)}${a.counts ? `: ${a.counts.train} to train, ${a.counts.eval} held out${a.counts.rejected ? `, ${a.counts.rejected} rejected` : ''}` : ''}`
    case 'run_started': return `Started run ${q(a.label)} on ${shortModel(a.base_model)}${a.free ? ' (free tier)' : a.estimate_usd != null ? ` (estimate ${fmtUsd(a.estimate_usd)})` : ''}`
    case 'plan_proposed': return `Proposed a training plan ${q(a.label)} on ${shortModel(a.base_model)}${a.free ? ' (free tier)' : a.estimate_usd != null ? ` (estimate ${fmtUsd(a.estimate_usd)})` : ''}`
    case 'plan_edited': return `Changed the plan before starting: ${Object.entries(a.changes || {}).map(([k, v]) => `${k} ${v.from} → ${v.to}`).join('; ')}`
    case 'plan_started': return `Started the plan ${q(a.label)}${a.free ? ' (free tier)' : a.estimate_usd != null ? ` (estimate ${fmtUsd(a.estimate_usd)})` : ''}`
    case 'plan_rejected': return `Rejected the plan ${q(a.label)}${a.reason ? `: ${a.reason}` : ''}`
    case 'run_continued': return `Continued training: ${a.steps} more step${a.steps === 1 ? '' : 's'} (to step ${a.to_step})`
    case 'settings_changed': return a.agent_runs === 'always_ask' ? 'Set agent runs to: always ask me' : 'Set agent runs to: start free runs automatically'
    case 'run_stop_requested': return 'Asked a run to stop'
    case 'run_finished': return a.outcome === 'completed' ? `Run finished after ${a.steps} steps` : `Run stopped after ${a.steps} steps (saved)`
    case 'run_failed': return `Run failed: ${a.outcome}`
    case 'publish_requested': return `Asked to publish ${q(a.label)}`
    case 'model_live': return `Model went live: ${shortModel(a.model)}`
    case 'publish_failed': return `Publishing failed: ${a.outcome}`
    case 'unpublish_requested': return `Asked to unpublish ${shortModel(a.model)}`
    case 'model_unloaded': return `Unpublished ${shortModel(a.model)}`
    case 'session_ended': return `Ended Fireworks training session ${a.session_id}`
    case 'adapter_unloaded': return `Unloaded ${shortModel(a.deployed_name)}`
    case 'tool_infer': return `Asked ${a.model ? shortModel(a.model) : 'a model'} a question${a.run_id ? ' (compare)' : ''}`
    default: return String(a.action || 'Action').replace(/_/g, ' ')
  }
}

const HIDE = new Set(['t', 'action', 'by'])
function detailRows(a) {
  return Object.entries(a).filter(([k, v]) => !HIDE.has(k) && v !== null && v !== undefined && v !== '').map(([k, v]) => [
    k.replace(/_/g, ' '),
    typeof v === 'object' ? <span key={k} className="fx-mono">{JSON.stringify(v)}</span> : <span key={k} className={/sha|_id|model|name/.test(k) ? 'fx-mono' : ''}>{String(v)}</span>,
  ])
}

const FILTERS = [['all', 'Everything'], ['agent', 'By agents'], ['money', 'Runs & publishing']]

export default function Audit({ api, state, go, home }) {
  const [items, setItems] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('all')
  useEffect(() => { api.audit().then((d) => setItems(d.audit || [])).catch((e) => setError(e.message)) }, [api])
  const runs = useMemo(() => new Set((state.runs || []).map((r) => r.id)), [state.runs])
  const shown = (items || []).filter((a) => filter === 'all' || (filter === 'agent' ? a.by?.kind === 'agent' : /run|plan|publish|model/.test(a.action || '')))

  return (
    <div className="fx-page">
      <TopBar title="Activity log" sub="Who did what, when, with which settings" onBack={() => go({ name: 'settings' })} />
      <div className="fx-seg" role="group" aria-label="Filter">
        {FILTERS.map(([k, label]) => <button key={k} type="button" aria-pressed={filter === k} onClick={() => setFilter(k)}>{label}</button>)}
      </div>
      {error && <Problem text={error} title="Couldn’t load the log" />}
      {!items && !error && <Spinner label="Loading…" />}
      {items && shown.length === 0 && <div className="fx-empty"><strong>Nothing recorded yet</strong><span>Every dataset, run, publish and agent action appears here.</span></div>}
      {shown.length > 0 && (
        <ul className="fx-audit">
          {shown.map((a, i) => (
            <li key={i}>
              <span className="fx-audit-what">{describeAudit(a)}</span>
              <span className="fx-audit-meta">
                <span>{fmtWhen(a.t)}</span>
                <Who by={a.by} verb="By" compact />
                {a.run_id && runs.has(a.run_id) && (
                  <button type="button" className="fx-inline-link" onClick={() => go({ name: 'run', id: a.run_id })}>open run</button>
                )}
              </span>
              {detailRows(a).length > 0 && (
                <details><summary>Details</summary><Kv rows={detailRows(a)} /></details>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
