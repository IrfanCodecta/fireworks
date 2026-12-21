import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Chat, ExternalLink, Robot, User, X } from '@openai/apps-sdk-ui/components/Icon'
import { BILLING_URL, advise } from './api.js'

// ---------------------------------------------------------------- formatting

export function fmtWhen(t) {
  if (!t) return ''
  const d = new Date(t * 1000)
  const now = new Date()
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  if (d.toDateString() === now.toDateString()) return `today ${time}`
  const y = new Date(now); y.setDate(now.getDate() - 1)
  if (d.toDateString() === y.toDateString()) return `yesterday ${time}`
  return `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${time}`
}

export function fmtAgo(t) {
  if (!t) return ''
  const s = Math.max(0, Date.now() / 1000 - t)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return fmtWhen(t)
}

export function fmtDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 60) return `${Math.round(seconds)} s`
  const m = Math.round(seconds / 60)
  if (m < 60) return `${m} min`
  return `${Math.floor(m / 60)} h ${m % 60} min`
}

export function fmtTokens(n) {
  if (!Number.isFinite(n)) return '—'
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k`
  return String(Math.round(n))
}

export function fmtUsd(v, { free } = {}) {
  if (free) return 'Free'
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  if (v === 0) return '$0.00'
  if (v < 0.01) return '< $0.01'
  return `$${v.toFixed(2)}`
}

export function fmtLoss(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return v >= 10 ? v.toFixed(1) : v.toFixed(3)
}

export function fmtLr(v) {
  if (!Number.isFinite(v)) return '—'
  return v.toExponential(0).replace('e-', ' × 10⁻').replace(/⁻(\d+)/, (_, d) => '⁻' + d.split('').map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join(''))
}

export function shortModel(id) {
  return String(id || '').split('/').pop()
}

// ---------------------------------------------------------------- status words

export const RUN_STATUS = {
  planned: ['wait', 'Waiting for you'],
  rejected: ['muted', 'Rejected'],
  resuming: ['wait', 'Resuming'],
  queued: ['wait', 'Queued'],
  preparing: ['wait', 'Preparing data'],
  starting: ['wait', 'Starting'],
  training: ['live', 'Training'],
  saving: ['wait', 'Saving'],
  stopping: ['wait', 'Stopping'],
  completed: ['ok', 'Finished'],
  stopped: ['muted', 'Stopped'],
  failed: ['bad', 'Failed'],
}

export const PUB_STATUS = {
  queued: ['wait', 'Queued'],
  promoting: ['wait', 'Creating model'],
  loading: ['wait', 'Loading'],
  deploying: ['wait', 'Loading'],
  published: ['ok', 'Live'],
  unpublishing: ['wait', 'Unpublishing'],
  unpublished: ['muted', 'Unpublished'],
  failed: ['bad', 'Failed'],
}

export function StatusChip({ map, status, waiting }) {
  const [tone, label] = map[status] || ['muted', status || 'Unknown']
  const t = waiting && tone !== 'bad' ? 'wait' : tone
  return <span className={`fx-chip is-${t}`}><i aria-hidden="true" />{waiting ? 'Waiting' : label}</span>
}

// ---------------------------------------------------------------- who did it

export function openChat(chatId) {
  if (!chatId) return
  window.parent.postMessage({ type: 'moebius:open-chat', chatId }, '*')
}

// Only the owner can undo a declined key request, in Möbius's own settings.
export const UNDO_REFUSAL = 'To change your answer, open Keys settings, find “You said no” and tap “Let it ask again” next to Fireworks Lab. Then come back here.'

// A new chat with an editable draft; the owner's own Send is what asks the agent.
export const ASK_DRAFT = 'Train a model on '
export function askAgent(draft = ASK_DRAFT) {
  window.parent.postMessage({ type: 'moebius:new-chat', draft }, '*')
}

export function Who({ by, verb = 'Started by', compact, link = true }) {
  if (!by || by.kind === 'owner') {
    return <span className="fx-who"><User width={14} height={14} aria-hidden="true" />{verb} you</span>
  }
  if (by.kind === 'system') {
    return <span className="fx-who">Fireworks Lab</span>
  }
  const who = by.helper ? 'a helper agent' : 'an agent'
  return (
    <span className="fx-who is-agent">
      <Robot width={14} height={14} aria-hidden="true" />
      {verb} {who}
      {link && by.chat_id && (
        <button type="button" className="fx-inline-link" onClick={(e) => { e.stopPropagation(); openChat(by.chat_id) }}>
          {compact ? 'chat' : 'open its chat'}<Chat width={12} height={12} aria-hidden="true" />
        </button>
      )}
    </span>
  )
}

// ---------------------------------------------------------------- building blocks

export function TopBar({ title, sub, onBack, right }) {
  return (
    <header className="fx-top">
      {onBack && (
        <button type="button" className="fx-btn fx-btn-icon" aria-label="Back" onClick={onBack}>
          <ArrowLeft width={20} height={20} aria-hidden="true" />
        </button>
      )}
      <div className="fx-top-text">
        <h1 className="fx-top-title">{title}</h1>
        {sub && <div className="fx-top-sub">{sub}</div>}
      </div>
      {right && <div className="fx-top-right">{right}</div>}
    </header>
  )
}

export function Callout({ tone = 'info', title, children, action }) {
  return (
    <div className={`fx-callout is-${tone}`} role={tone === 'bad' ? 'alert' : undefined}>
      <div className="fx-callout-main">
        {title && <strong>{title}</strong>}
        {children && <div>{children}</div>}
      </div>
      {action}
    </div>
  )
}

// A failure in plain words with the one next step that fixes it.
export function Problem({ text, onConnect, title = 'Something went wrong' }) {
  if (!text) return null
  const tip = advise(text)
  let action = null
  if (tip?.action === 'billing') {
    action = <a className="fx-btn fx-btn-primary" href={BILLING_URL} target="_blank" rel="noopener noreferrer">Add credits in Fireworks<ExternalLink width={14} height={14} aria-hidden="true" /></a>
  } else if (tip?.action === 'connect' && onConnect) {
    action = <button type="button" className="fx-btn fx-btn-primary" onClick={onConnect}>Open Connection</button>
  }
  return (
    <Callout tone="bad" title={tip?.title || title} action={action}>
      {tip ? <>{tip.body}<details className="fx-raw"><summary>What Fireworks said</summary><p>{text}</p></details></> : text}
    </Callout>
  )
}

export function Sheet({ open, title, children, onClose, actions, wide }) {
  const ref = useRef(null)
  useEffect(() => {
    const dialog = ref.current
    if (!open || !dialog) return undefined
    const opener = document.activeElement
    if (!dialog.open) dialog.showModal()
    let back = window.mobius?.nav?.open?.('fx-sheet', { onBack: () => { back = null; dialog.close() } })
    return () => {
      back?.close?.()
      opener?.focus?.()
    }
  }, [open])
  if (!open) return null
  return (
    <dialog ref={ref} className={`fx-sheet${wide ? ' is-wide' : ''}`} aria-label={title} onClose={onClose}
      onClick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close() }}>
      <div className="fx-sheet-inner">
        <div className="fx-sheet-head">
          <h2 className="fx-sheet-title">{title}</h2>
          <button type="button" className="fx-btn fx-btn-icon" aria-label="Close" onClick={() => ref.current?.close()}>
            <X width={18} height={18} aria-hidden="true" />
          </button>
        </div>
        {children}
        {actions && <div className="fx-sheet-actions">{actions(() => ref.current?.close())}</div>}
      </div>
    </dialog>
  )
}

export function useAsync() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = async (fn) => {
    setBusy(true); setError('')
    try { return await fn() } catch (e) {
      setError(e?.message || 'Something went wrong.')
      window.mobius?.signal?.('error', { message: String(e?.message || e).slice(0, 200) })
      return undefined
    } finally { setBusy(false) }
  }
  return { busy, error, setError, run }
}

export function Spinner({ label }) {
  return <span className="fx-spin" role="status"><i aria-hidden="true" />{label}</span>
}

export function Kv({ rows }) {
  return (
    <dl className="fx-kv">
      {rows.filter(Boolean).map(([k, v]) => (
        <div key={k} className="fx-kv-row"><dt>{k}</dt><dd>{v}</dd></div>
      ))}
    </dl>
  )
}
