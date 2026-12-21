import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CSS } from './style.js'
import { ACTIVE_PUB, ACTIVE_RUN, makeApi } from './api.js'
import { Spinner } from './common.jsx'
import Home from './Home.jsx'
import Settings from './Settings.jsx'
import Wizard from './Wizard.jsx'
import RunPage from './RunPage.jsx'
import Audit from './Audit.jsx'
import EvalPage from './Evals.jsx'
import { UseCaseJob, UseCaseNew } from './UseCase.jsx'

const VIEWS = new Set(['home', 'settings', 'new', 'run', 'audit', 'eval', 'usecase', 'job'])

function useVisible() {
  const [visible, setVisible] = useState(() => window.mobius?.visible !== false)
  useEffect(() => {
    const sub = window.mobius?.onVisibilityChange
    if (typeof sub === 'function') return sub((v) => setVisible(!!v))
    const on = () => setVisible(!document.hidden)
    document.addEventListener('visibilitychange', on)
    return () => document.removeEventListener('visibilitychange', on)
  }, [])
  return visible
}

// One connection verdict from the vault answer and the service's account check.
export function connectionOf(state, ask, check) {
  const key = ask || state?.connection?.key || {}
  const status = key.status || 'none'
  const missing = key.sites_not_allowed || []
  const account = check?.account || state?.connection?.account || null
  const error = check?.error || null
  let phase
  if (status === 'paused') phase = 'paused'
  else if (status === 'denied') phase = 'denied'
  else if (status === 'pending') phase = 'pending'
  else if (status === 'error') phase = 'error'
  else if (status !== 'granted') phase = 'none'
  else if (missing.length) phase = key.sites_request === 'denied' ? 'sites_denied' : 'sites_pending'
  else if (error) phase = 'error'
  else if (!account) phase = 'checking'
  else phase = 'ready'
  return { status, phase, account, error, ready: phase === 'ready', missing }
}

export default function App({ appId, token }) {
  const api = useMemo(() => makeApi(appId, token), [appId, token])
  const visible = useVisible()
  const [state, setState] = useState(null)
  const [loadError, setLoadError] = useState('')
  const [view, setView] = useState({ name: 'home' })
  const [ask, setAsk] = useState(null)        // latest vault answer this session
  const [check, setCheck] = useState(null)    // latest POST /connection answer
  const [checking, setChecking] = useState(false)
  const navRef = useRef(null)
  const signalled = useRef(false)
  const restored = useRef(false)

  const refresh = useCallback(async () => {
    try {
      const s = await api.state()
      setState(s); setLoadError('')
      if (!signalled.current) {
        signalled.current = true
        window.mobius?.signal?.('app_ready', { item_count: (s.runs || []).length })
      }
      return s
    } catch (e) {
      setLoadError(e.message)
      return null
    }
  }, [api])

  // Ask the vault (which is also how an app checks), then confirm the account.
  const connect = useCallback(async ({ refreshModels = false } = {}) => {
    setChecking(true)
    try {
      let answer
      try { answer = await api.askKey() } catch (e) { setAsk({ status: 'error' }); setCheck({ ok: false, error: e.message }); return }
      setAsk(answer)
      if (answer.status !== 'granted' || answer.sites_not_allowed.length) {
        await api.connection({ key_status: answer }).catch(() => {})
        return
      }
      try {
        const out = await api.connection({ key_status: answer, refresh_models: refreshModels })
        setCheck({ ok: !!out.ok, error: out.ok ? null : out.error, account: out.connection?.account })
      } catch (e) {
        setCheck({ ok: false, error: e.message })
      }
    } finally {
      setChecking(false)
      refresh()
    }
  }, [api, refresh])

  // First load: state, then a silent re-check if the app asked before (asking
  // for an already-approved key shows the owner nothing).
  useEffect(() => {
    (async () => {
      const s = await refresh()
      if (s?.connection?.key?.status) connect({ refreshModels: !(s.catalog?.models || []).length })
    })()
  }, [refresh]) // eslint-disable-line react-hooks/exhaustive-deps

  const conn = connectionOf(state, ask, check)
  // A refusal stands until the owner lets the app ask again in Settings › Keys;
  // asking before that only hears "denied". So the button sends them there, and
  // the app keeps checking, which shows the request again once they allow it.
  const declined = ['denied', 'sites_denied'].includes(conn.phase)
  const reviewRefusal = useCallback(() => {
    window.parent.postMessage({ type: 'moebius:open-settings', section: 'keys' }, '*')
  }, [])
  const waitingOwner = declined || ['pending', 'sites_pending'].includes(conn.phase)
  const busy = useMemo(() => !!state && ((state.runs || []).some((r) => ACTIVE_RUN.has(r.status))
    || (state.publishes || []).some((p) => ACTIVE_PUB.has(p.status) || (p.status === 'published' && p.picker?.state === 'pending'))), [state])

  // Poll while visible: fast while something trains, and re-check the key
  // while it waits for the owner, so the screen moves on once approved.
  useEffect(() => {
    if (!visible) return undefined
    const tick = () => (waitingOwner ? connect() : refresh())
    const id = setInterval(tick, busy || waitingOwner ? 6000 : 30000)
    return () => clearInterval(id)
  }, [visible, busy, waitingOwner, refresh, connect])
  const wasVisible = useRef(visible)
  useEffect(() => {
    if (visible && !wasVisible.current) { if (waitingOwner) connect(); else refresh() }
    wasVisible.current = visible
  }, [visible, waitingOwner, connect, refresh])
  useEffect(() => window.mobius?.onActivity?.(() => refresh()), [refresh])

  // ------------------------------------------------------------ navigation
  const go = useCallback((target) => {
    const next = target.name === 'connect' ? { ...target, name: 'settings' } : target
    navRef.current?.close?.()
    navRef.current = null
    setView(next)
    window.scrollTo?.(0, 0)
    const nav = window.mobius?.nav
    if (next.name === 'home') {
      try { nav?.setLocation?.(null) } catch { /* unsupported */ }
      return
    }
    try { nav?.setLocation?.({ name: next.name, id: next.id }) } catch { /* unsupported */ }
    if (typeof nav?.open !== 'function') return
    const handle = nav.open(`fx-${next.name}`, {
      onBack: () => {
        if (navRef.current === handle) navRef.current = null
        setView({ name: 'home' })
        try { nav.setLocation?.(null) } catch { /* unsupported */ }
      },
      onForward: () => { navRef.current = handle; setView(next) },
    })
    navRef.current = handle
  }, [])
  const home = useCallback(() => { go({ name: 'home' }); refresh() }, [go, refresh])

  // Restore the place after a frame reload, checked against loaded data.
  useEffect(() => {
    if (!state || restored.current) return
    restored.current = true
    const loc = window.mobius?.nav?.location
    if (!loc || !VIEWS.has(loc.name) || loc.name === 'home') return
    if (loc.name === 'run' && !(state.runs || []).some((r) => r.id === loc.id)) return
    if (['eval', 'job'].includes(loc.name) && !/^[a-z]+_[0-9a-f]{6,}$/.test(String(loc.id || ''))) return
    go({ name: loc.name, id: loc.id })
  }, [state, go])

  // A chat block (or link) can open one run or plan: intent "run:<id>".
  useEffect(() => {
    function onMessage(e) {
      if (e.source !== window.parent || e.data?.type !== 'moebius:app-intent') return
      const [kind, id] = String(e.data.intent || '').split(':')
      if ((kind === 'run' || kind === 'plan') && /^run_[0-9a-f]{6,}$/.test(id || '')) { go({ name: 'run', id }); refresh() }
      else if (kind === 'home') go({ name: 'home' })
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [go, refresh])

  const ctx = { api, state, refresh, conn, connect, declined, reviewRefusal, checking, go, home }

  let body
  if (!state && !loadError) {
    body = <div className="fx-page"><div className="fx-empty" style={{ marginTop: 48 }}><Spinner label="Loading Fireworks Lab…" /></div></div>
  } else if (!state) {
    body = (
      <div className="fx-page">
        <div className="fx-hero"><div className="fx-mark" aria-hidden="true" /><div className="fx-hero-text"><h1>Fireworks Lab</h1></div></div>
        <div className="fx-empty" role="alert">
          <strong>Fireworks Lab couldn’t load</strong>
          <span>{loadError}</span>
          <button type="button" className="fx-btn fx-btn-primary" onClick={refresh}>Try again</button>
        </div>
      </div>
    )
  } else if (view.name === 'settings') body = <Settings {...ctx} />
  else if (view.name === 'new') body = <Wizard {...ctx} preset={view.preset} />
  else if (view.name === 'run') body = <RunPage key={view.id} {...ctx} runId={view.id} focus={view.focus} />
  else if (view.name === 'audit') body = <Audit {...ctx} />
  else if (view.name === 'eval') body = <EvalPage key={view.id} {...ctx} evalId={view.id} />
  else if (view.name === 'usecase') body = <UseCaseNew {...ctx} preset={view.preset} />
  else if (view.name === 'job') body = <UseCaseJob key={view.id} {...ctx} jobId={view.id} />
  else body = <Home {...ctx} />

  return (
    <div className="fx-root">
      <style>{CSS}</style>
      {body}
    </div>
  )
}
