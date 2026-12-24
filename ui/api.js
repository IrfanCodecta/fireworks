// Fireworks Lab frame <-> service client, key-vault handshake and plain-language errors.

export const KEY = 'fireworks'
export const FIREWORKS_HOST = 'api.fireworks.ai'
export const BILLING_URL = 'https://app.fireworks.ai/account/billing'
export const ACTIVE_RUN = new Set(['queued', 'preparing', 'starting', 'resuming', 'training', 'saving', 'stopping'])
export const ACTIVE_PUB = new Set(['queued', 'promoting', 'loading', 'deploying', 'unpublishing'])

// What the vault card asks the owner for: everything the service and runner call
// on api.fireworks.ai (account + models, training sessions, checkpoints,
// promote, serverless loading, chat completions for tokenizing and compare).
export const KEY_REQUEST = {
  key: KEY,
  reason: 'Fine-tunes models on your Fireworks account (training, evaluation, publishing and unloading adapters) and runs GLM 5.3 in your chats.',
  sites: [
    { host: FIREWORKS_HOST, methods: ['GET', 'POST'], paths: ['/inference/v1/*', '/training/v1/serverless/*', '/v1/accounts', '/v1/accounts/*'] },
    { host: FIREWORKS_HOST, methods: ['DELETE'], paths: ['/v1/accounts/*'] },
  ],
}
const INJECT = { type: 'header', name: 'Authorization', prefix: 'Bearer ' }

export class LabError extends Error {
  constructor(message, status = 0) {
    super(message)
    this.status = status
  }
}

function plain(message, status) {
  if (status === 404 && /service not found/i.test(message || '')) {
    return 'Fireworks Lab’s background service is not running yet. It starts once the app finishes installing; try again in a minute.'
  }
  if (status === 504 || status === 502) return message || 'Fireworks took too long to answer. Try again.'
  if (status >= 500 && !message) return 'Fireworks Lab hit an unexpected error. Try again.'
  return message || `Something went wrong (${status}).`
}

export function makeApi(appId, token) {
  const auth = { Authorization: `Bearer ${token}` }

  async function call(path, { method = 'GET', body } = {}) {
    let res
    try {
      res = await fetch(`/api/apps/${appId}/service/${path}`, {
        method,
        headers: body !== undefined ? { ...auth, 'Content-Type': 'application/json' } : auth,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      })
    } catch {
      throw new LabError('Could not reach Fireworks Lab. Check your connection and try again.')
    }
    let data = null
    try { data = await res.json() } catch { /* empty or non-JSON */ }
    if (!res.ok) throw new LabError(plain(data?.error || data?.detail, res.status), res.status)
    return data
  }

  // Asking is also how an app checks: granted / pending / denied / paused,
  // plus sites_not_allowed + sites_request when only some sites are approved.
  async function askKey() {
    const send = (withInject) => fetch('/api/keys/requests', {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify(withInject ? { ...KEY_REQUEST, inject: INJECT } : KEY_REQUEST),
    })
    let res
    try {
      res = await send(true)
      // A key the app already holds keeps its own recipe; asking for its extra
      // sites again must omit inject.
      if (res.status === 409) res = await send(false)
    } catch {
      throw new LabError('Could not reach Möbius to check the Fireworks key.')
    }
    const data = await res.json().catch(() => ({}))
    if (!res.ok && !data.status) throw new LabError(data.detail || data.error || `The key vault answered ${res.status}.`, res.status)
    return {
      status: data.status || 'none',
      sites_not_allowed: data.sites_not_allowed || [],
      sites_request: data.sites_request || null,
    }
  }

  // This app's models as Möbius serves them, and the ones the owner hid from the picker.
  async function pickerModels() {
    const read = async (path) => {
      const res = await fetch(path, { headers: auth })
      if (!res.ok) throw new LabError(`Möbius answered ${res.status}.`, res.status)
      return res.json()
    }
    const [registry, prefs] = await Promise.all([read('/api/models'), read('/api/owner/model-prefs')])
    return { models: registry.providers?.[`app-${appId}`] || [], hidden: prefs.hidden_ids || [] }
  }

  return {
    call,
    askKey,
    pickerModels,
    state: () => call('state'),
    connection: (body) => call('connection', { method: 'POST', body }),
    sessions: () => call('fireworks/sessions'),
    endSession: (session_id) => call('fireworks/sessions/end', { method: 'POST', body: { session_id } }),
    loaded: () => call('fireworks/loaded'),
    unload: (deployed_name) => call('fireworks/unload', { method: 'POST', body: { deployed_name } }),
    validate: (body) => call('datasets/validate', { method: 'POST', body }),
    createDataset: (body) => call('datasets', { method: 'POST', body }),
    dataset: (id) => call(`datasets/${encodeURIComponent(id)}`),
    estimate: (body) => call('estimate', { method: 'POST', body }),
    startRun: (body) => call('runs', { method: 'POST', body }),
    run: (id) => call(`runs/${encodeURIComponent(id)}`),
    stopRun: (id) => call(`runs/${encodeURIComponent(id)}/stop`, { method: 'POST', body: {} }),
    renameRun: (id, label) => call(`runs/${encodeURIComponent(id)}/rename`, { method: 'POST', body: { label } }),
    continueRun: (id, body) => call(`runs/${encodeURIComponent(id)}/continue`, { method: 'POST', body }),
    startPlan: (id, body) => call(`runs/${encodeURIComponent(id)}/plan/start`, { method: 'POST', body }),
    rejectPlan: (id, reason) => call(`runs/${encodeURIComponent(id)}/plan/reject`, { method: 'POST', body: { reason } }),
    saveSettings: (body) => call('settings', { method: 'POST', body }),
    publish: (body) => call('publish', { method: 'POST', body }),
    unpublish: (publish_id) => call('unpublish', { method: 'POST', body: { publish_id } }),
    compare: (body) => call('compare', { method: 'POST', body }),
    audit: () => call('audit?limit=300'),
    // use cases (usecases/api.py, under /usecases)
    ucTemplates: () => call('usecases/templates'),
    ucJobs: () => call('usecases/jobs'),
    ucCreate: (body) => call('usecases/jobs', { method: 'POST', body }),
    ucJob: (id) => call(`usecases/jobs/${encodeURIComponent(id)}`),
    ucSettings: (id, settings) => call(`usecases/jobs/${encodeURIComponent(id)}/settings`, { method: 'POST', body: { settings } }),
    ucStart: (id, body = {}) => call(`usecases/jobs/${encodeURIComponent(id)}/start`, { method: 'POST', body }),
    ucCancel: (id) => call(`usecases/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: {} }),
    ucRows: (id, q) => call(`usecases/jobs/${encodeURIComponent(id)}/rows?${new URLSearchParams(q)}`),
    ucReview: (id, actions) => call(`usecases/jobs/${encodeURIComponent(id)}/review`, { method: 'POST', body: { actions } }),
    ucExport: (id, body = {}) => call(`usecases/jobs/${encodeURIComponent(id)}/export`, { method: 'POST', body }),
    ucDelete: (id) => call(`usecases/jobs/${encodeURIComponent(id)}/delete`, { method: 'POST', body: {} }),
    // evals (evals/harness.py, under /evals)
    evRubrics: () => call('evals/rubrics'),
    evEstimate: (body) => call('evals/estimate', { method: 'POST', body }),
    evStart: (body) => call('evals', { method: 'POST', body }),
    evList: (runId) => call(`evals${runId ? `?run_id=${encodeURIComponent(runId)}` : ''}`),
    evGet: (id) => call(`evals/${encodeURIComponent(id)}`),
    evStop: (id) => call(`evals/${encodeURIComponent(id)}/stop`, { method: 'POST', body: {} }),
    // data doctor (datadoctor/api.py)
    doctor: (id, q = {}) => call(`datasets/${encodeURIComponent(id)}/doctor?${new URLSearchParams(Object.entries(q).filter(([, v]) => v != null && v !== ''))}`),
    doctorFix: (id, body) => call(`datasets/${encodeURIComponent(id)}/doctor/fix`, { method: 'POST', body }),
    growJob: (id) => call(`datasets/${encodeURIComponent(id)}/grow`),
    growEstimate: (id, body) => call(`datasets/${encodeURIComponent(id)}/grow/estimate`, { method: 'POST', body }),
    growStart: (id, body) => call(`datasets/${encodeURIComponent(id)}/grow`, { method: 'POST', body }),
    growReview: (job, actions) => call(`grow/${encodeURIComponent(job)}/review`, { method: 'POST', body: { actions } }),
    growApply: (job) => call(`grow/${encodeURIComponent(job)}/apply`, { method: 'POST', body: {} }),
    growCancel: (job) => call(`grow/${encodeURIComponent(job)}/cancel`, { method: 'POST', body: {} }),
  }
}

// Turn a raw failure into what the owner should do next.
export function advise(text) {
  const t = String(text || '').toLowerCase()
  if (/balance|credit|insufficient|billing|payment|quota exceeded|out of funds|spend limit/.test(t)) {
    return { title: 'Your Fireworks balance is too low', body: 'Fireworks refused to bill this work. Add credits in Fireworks, then start the run again.', action: 'billing' }
  }
  if (/not allowed to use your fireworks key|approve the key request|allow fireworks lab/.test(t)) {
    return { title: 'Fireworks Lab needs your key approval', body: 'Approve the Fireworks key request so Fireworks Lab can reach the training addresses.', action: 'connect' }
  }
  if (/inference user cannot|permission|forbidden|unauthori[sz]ed|invalid api key|401|403/.test(t)) {
    return { title: 'Your Fireworks key can’t do this', body: 'The saved Fireworks key is not allowed to train. Give its service account a training role in Fireworks, or replace the key in Settings › Keys.', action: 'connect' }
  }
  if (/one free training session|free training slot|training slot/.test(t)) {
    return { title: 'The free training slot is busy', body: 'Fireworks runs one free session per model at a time. End the other session under Connection, or wait for it to finish.', action: 'connect' }
  }
  if (/3 loaded adapters|all 3 are in use/.test(t)) {
    return { title: 'All 3 model slots for this base are in use', body: 'Unpublish a model you no longer need (or unload one under Connection), then publish again.', action: 'connect' }
  }
  if (/sequence length|longer than the maximum/.test(t)) {
    return { title: 'Your examples are too long', body: 'Start a new run with a longer maximum length, or shorten the longest examples.', action: null }
  }
  return null
}
