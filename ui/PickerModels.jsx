// Which of this app's models the Möbius model picker shows, and the button for
// the owner's controls: Möbius draws them over the app (window.mobius.modelControls).
import { useCallback, useEffect, useState } from 'react'
import { Brain, ChevronRight } from '@openai/apps-sdk-ui/components/Icon'

// `{shown, total, isHidden(modelId)}`, or null until both lists are read. A
// failed read keeps the last answer: the row then opens the controls without a count.
export function usePickerModels(api) {
  const [value, setValue] = useState(null)
  const reload = useCallback(async () => {
    try {
      const { models, hidden } = await api.pickerModels()
      const off = new Set(hidden)
      setValue({ total: models.length, shown: models.filter((m) => !off.has(m.id)).length, isHidden: (id) => off.has(id) })
    } catch { /* offline or restarting: read again next time */ }
  }, [api])
  useEffect(() => {
    reload()
    return window.mobius?.onVisibilityChange?.((visible) => { if (visible) reload() })
  }, [reload])
  return { picker: value, reload }
}

// An older Möbius manages these in its own Settings and has no controls to open.
export const canManagePicker = () => typeof window.mobius?.modelControls?.open === 'function'

export function PickerModelsRow({ picker, reload }) {
  const [error, setError] = useState('')
  async function open() {
    setError('')
    try { await window.mobius.modelControls.open() } catch (e) { setError(e.message) }
    reload()
  }
  return (
    <>
      <button type="button" className="fx-run" onClick={open} aria-haspopup="dialog">
        <Brain width={18} height={18} aria-hidden="true" />
        <div className="fx-run-main">
          <span className="fx-run-title">Choose models for chats and background tasks</span>
          {picker && <span className="fx-run-meta"><span>{picker.shown} of {picker.total} in the model picker</span></span>}
        </div>
        <ChevronRight className="fx-run-chev" width={18} height={18} aria-hidden="true" />
      </button>
      {error && <p className="fx-err" role="alert" style={{ padding: '0 16px 12px' }}>{error}</p>}
    </>
  )
}
