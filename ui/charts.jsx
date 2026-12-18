import { useMemo } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmtLoss } from './common.jsx'

// Categorical slots 1 and 2 of the validated reference palette (blue, orange).
const TRAIN = 'var(--fx-series-1)'
const EVAL = 'var(--fx-series-2)'

function Tip({ active, label, payload, format }) {
  if (!active || !payload?.length) return null
  const rows = payload.filter((p) => p.value !== null && p.value !== undefined)
  if (!rows.length) return null
  return (
    <div className="fx-tip">
      <b>Step {label}</b>
      {rows.map((p) => (
        <span key={p.dataKey}><i style={{ background: p.color }} aria-hidden="true" />{p.name}<strong>{format(p.value)}</strong></span>
      ))}
    </div>
  )
}

function axisTick(v) {
  if (!Number.isFinite(v)) return ''
  if (Math.abs(v) < 0.01 && v !== 0) return v.toExponential(0)
  return v >= 10 ? v.toFixed(0) : v.toFixed(2)
}

export function LossChart({ metrics, evals, totalSteps }) {
  const data = useMemo(() => {
    const byStep = new Map()
    for (const m of metrics || []) if (Number.isFinite(m.loss)) byStep.set(m.step, { step: m.step, train: m.loss })
    for (const e of evals || []) {
      if (!Number.isFinite(e.loss)) continue
      byStep.set(e.step, { ...(byStep.get(e.step) || { step: e.step }), eval: e.loss })
    }
    return [...byStep.values()].sort((a, b) => a.step - b.step)
  }, [metrics, evals])
  const hasEval = data.some((d) => d.eval !== undefined)
  const trainPts = data.filter((d) => d.train !== undefined)
  const lastTrain = trainPts.at(-1)?.train
  const lastEval = data.filter((d) => d.eval !== undefined).at(-1)?.eval
  const first = trainPts[0]?.train
  if (data.length < 1) {
    return <div className="fx-chart-empty">The curve appears after the first training step. The first step warms up and can take a few minutes.</div>
  }
  return (
    <figure className="fx-chart" aria-label="Loss per step">
      <div className="fx-chart-head">
        <div className="fx-legend">
          <span><i style={{ background: TRAIN }} aria-hidden="true" />Training loss <strong>{fmtLoss(lastTrain)}</strong></span>
          {hasEval && <span><i style={{ background: EVAL }} className="is-dashed" aria-hidden="true" />Held-out loss <strong>{fmtLoss(lastEval)}</strong></span>}
        </div>
        {Number.isFinite(first) && Number.isFinite(lastTrain) && trainPts.length > 1 && (
          <span className="fx-chart-delta">{lastTrain <= first ? '↓' : '↑'} {Math.abs(((lastTrain - first) / first) * 100).toFixed(0)}% since step 1</span>
        )}
      </div>
      <div className="fx-chart-plot">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
            <CartesianGrid vertical={false} stroke="var(--border)" strokeDasharray="2 4" />
            <XAxis dataKey="step" type="number" domain={[0, Math.max(totalSteps || 0, data.at(-1)?.step || 1)]} allowDecimals={false}
              tick={{ fill: 'var(--muted)', fontSize: 11 }} tickLine={false} axisLine={{ stroke: 'var(--border)' }} />
            <YAxis width={44} tickFormatter={axisTick} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickLine={false} axisLine={false} domain={[0, 'auto']} />
            <Tooltip content={<Tip format={fmtLoss} />} cursor={{ stroke: 'var(--muted)', strokeWidth: 1, strokeDasharray: '3 3' }} />
            <Line type="monotone" dataKey="train" name="Training loss" stroke={TRAIN} strokeWidth={2} dot={data.length < 3 ? { r: 4 } : false}
              activeDot={{ r: 5, strokeWidth: 2, stroke: 'var(--surface)' }} connectNulls isAnimationActive={false} />
            {hasEval && (
              <Line type="monotone" dataKey="eval" name="Held-out loss" stroke={EVAL} strokeWidth={2} strokeDasharray="6 4"
                dot={{ r: 4, strokeWidth: 2, stroke: 'var(--surface)', fill: EVAL }} activeDot={{ r: 5 }} connectNulls isAnimationActive={false} />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </figure>
  )
}
