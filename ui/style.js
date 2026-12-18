export const CSS = `
* { box-sizing: border-box; }
.fx-root {
  --fx-series-1: #257de0; --fx-series-2: #f47230;
  --fx-ok: #1f9d5a; --fx-wait: #c98410; --fx-bad: #d6454f; --fx-live: #257de0;
  --fx-col: 680px;
  position: relative; min-height: 100dvh; overflow-x: clip;
  background: var(--bg); color: var(--text); font-family: var(--font);
  -webkit-font-smoothing: antialiased; font-size: 15px; line-height: 1.45;
}
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .fx-root { --fx-series-1: #338ced; --fx-series-2: #e76624; --fx-live: #338ced; } }
:root[data-theme="dark"] .fx-root { --fx-series-1: #338ced; --fx-series-2: #e76624; --fx-live: #338ced; }
.fx-page { width: 100%; max-width: var(--fx-col); margin: 0 auto; padding: 0 16px 56px; display: flex; flex-direction: column; gap: 18px; }
.fx-page.is-wide { --fx-col: 880px; }

/* top bar */
.fx-top { position: sticky; top: 0; z-index: 5; display: flex; align-items: center; gap: 8px; min-height: 56px;
  padding: max(8px, var(--mobius-safe-top, 0px)) 0 8px; background: var(--bg); }
.fx-top::after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; border-bottom: 1px solid var(--border); }
.fx-top-text { flex: 1; min-width: 0; }
.fx-top-title { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.015em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fx-top-sub { font-size: 12.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fx-top-right { display: flex; gap: 6px; align-items: center; flex: none; }

/* brand */
.fx-hero { display: flex; align-items: center; gap: 14px; padding-top: max(18px, var(--mobius-safe-top, 0px)); }
.fx-mark { width: 44px; height: 44px; border-radius: 13px; flex: none;
  background: radial-gradient(circle at 50% 50%, #fff1d6 0 13%, transparent 14%), conic-gradient(from 20deg, #ff783c, #ffbe46, #ff5a78, #b478ff, #ff783c); }
.fx-hero h1 { margin: 0; font-size: 22px; font-weight: 750; letter-spacing: -0.02em; }
.fx-hero-sub { font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.fx-hero-text { flex: 1; min-width: 0; }

/* sections */
.fx-section { display: flex; flex-direction: column; gap: 10px; }
.fx-section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; }
.fx-h2 { margin: 0; font-size: 13px; font-weight: 700; color: var(--muted); letter-spacing: .02em; }
.fx-h3 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
.fx-p { margin: 0; color: var(--muted); font-size: 14px; line-height: 1.5; }
.fx-small { font-size: 12.5px; color: var(--muted); line-height: 1.45; }
.fx-mono { font-family: var(--mono, ui-monospace, SFMono-Regular, Menlo, monospace); font-size: 12.5px; overflow-wrap: anywhere; }
.fx-panel { background: var(--surface); border-radius: 16px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
.fx-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.fx-between { display: flex; gap: 10px; align-items: center; justify-content: space-between; }
.fx-grow { flex: 1; min-width: 0; }

/* buttons */
.fx-btn { display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 44px; padding: 10px 16px;
  border-radius: 11px; border: 0; background: var(--surface-2, var(--surface)); color: var(--text);
  font-family: var(--font); font-size: 15px; font-weight: 600; cursor: pointer; text-decoration: none; white-space: nowrap;
  transition: background .14s ease, transform .1s ease; }
.fx-btn:active:not(:disabled) { transform: scale(0.98); }
.fx-btn:focus-visible, .fx-pick:focus-visible, .fx-run:focus-visible, .fx-inline-link:focus-visible, .fx-seg button:focus-visible, .fx-drop:focus-within { outline: 2px solid var(--accent); outline-offset: 2px; }
.fx-btn:disabled { opacity: .45; cursor: not-allowed; }
.fx-btn-primary { background: var(--btn-fill, var(--surface-2)); font-weight: 700;
  box-shadow: inset 0 0 0 1px var(--btn-edge, color-mix(in srgb, var(--text) 14%, transparent)); }
.fx-btn-strong { background: var(--strong-fill, var(--text)); color: var(--strong-fg, var(--bg)); font-weight: 700; }
.fx-btn-secondary { background: transparent; box-shadow: inset 0 0 0 1px var(--border); font-weight: 550; }
.fx-btn-ghost { background: transparent; }
.fx-btn-danger { background: transparent; color: var(--fx-bad); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--fx-bad) 45%, var(--border)); }
.fx-btn-danger-fill { background: var(--danger-fill, var(--fx-bad)); color: #fff; }
.fx-btn-icon { width: 44px; padding: 0; background: transparent; color: var(--text); flex: none; }
.fx-btn-block { width: 100%; }
.fx-btn-big { min-height: 54px; font-size: 16px; border-radius: 14px; }
@media (hover: hover) {
  .fx-btn-primary:hover:not(:disabled) { background: var(--btn-fill-hover, color-mix(in srgb, var(--surface-2) 88%, var(--text))); }
  .fx-btn-secondary:hover:not(:disabled), .fx-btn-ghost:hover:not(:disabled), .fx-btn-icon:hover:not(:disabled) { background: var(--hover-wash, color-mix(in srgb, var(--text) 6%, transparent)); }
  .fx-btn-strong:hover:not(:disabled) { opacity: .9; }
}
.fx-inline-link { display: inline-flex; align-items: center; gap: 3px; background: none; border: 0; padding: 2px 0; margin-left: 4px;
  color: inherit; font: inherit; font-weight: 600; text-decoration: underline; text-underline-offset: 2px; cursor: pointer; }
.fx-actions { display: flex; gap: 10px; flex-wrap: wrap; }
.fx-actions > .fx-btn { flex: 1 1 auto; }

/* chips */
.fx-chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px 3px 8px; border-radius: 999px; white-space: nowrap;
  font-size: 12.5px; font-weight: 650; background: var(--surface-2, var(--surface)); color: var(--text); }
.fx-chip i { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.fx-chip.is-ok i { background: var(--fx-ok); } .fx-chip.is-wait i { background: var(--fx-wait); }
.fx-chip.is-bad i { background: var(--fx-bad); } .fx-chip.is-live i { background: var(--fx-live); }
.fx-badge { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 650;
  background: var(--surface-2, var(--surface)); color: var(--text); white-space: nowrap; }
.fx-badge.is-ok { background: color-mix(in srgb, var(--fx-ok) 14%, var(--surface-2, var(--surface))); }
.fx-badge.is-warn { background: color-mix(in srgb, var(--fx-wait) 16%, var(--surface-2, var(--surface))); }
.fx-badge.is-star { background: color-mix(in srgb, #ff783c 16%, var(--surface-2, var(--surface))); }
.fx-badges { display: flex; gap: 6px; flex-wrap: wrap; }
.fx-who { display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; }

/* callouts */
.fx-callout { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; padding: 12px 14px; border-radius: 12px; font-size: 14px; line-height: 1.5;
  background: color-mix(in srgb, var(--accent) 8%, var(--surface)); }
.fx-callout-main { flex: 1 1 240px; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.fx-callout.is-warn { background: color-mix(in srgb, var(--fx-wait) 13%, var(--surface)); }
.fx-callout.is-bad { background: color-mix(in srgb, var(--fx-bad) 11%, var(--surface)); }
.fx-callout.is-ok { background: color-mix(in srgb, var(--fx-ok) 11%, var(--surface)); }
.fx-raw summary { cursor: pointer; font-size: 12.5px; color: var(--muted); margin-top: 4px; }
.fx-raw p { margin: 4px 0 0; font-size: 12.5px; color: var(--muted); overflow-wrap: anywhere; }

/* home board */
.fx-home-head { display: flex; align-items: center; gap: 10px; padding-top: max(16px, var(--mobius-safe-top, 0px)); }
.fx-home-head .fx-mark { width: 34px; height: 34px; border-radius: 10px; }
.fx-home-title { flex: 1; min-width: 0; margin: 0; font-size: 20px; font-weight: 750; letter-spacing: -0.02em; }
.fx-status { display: inline-flex; align-items: center; gap: 7px; min-height: 44px; padding: 0 10px; border: 0; border-radius: 999px;
  background: transparent; color: var(--muted); font: inherit; font-size: 13px; font-weight: 600; cursor: pointer; }
.fx-status i { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
.fx-status i.is-ok { background: var(--fx-ok); } .fx-status i.is-wait { background: var(--fx-wait); } .fx-status i.is-bad { background: var(--fx-bad); }
.fx-status:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (hover: hover) { .fx-status:hover { background: var(--hover-wash, color-mix(in srgb, var(--text) 6%, transparent)); } }
/* A plan waiting for the owner: the warm rail marks a decision only the owner can make. */
.fx-plan { position: relative; display: flex; flex-direction: column; gap: 8px; padding: 16px 16px 16px 20px; border-radius: 16px;
  background: color-mix(in srgb, #ff783c 7%, var(--surface)); overflow: hidden; }
.fx-plan::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: linear-gradient(#ff783c, #ff5a78); }
.fx-plan.is-flat { background: var(--surface); }
.fx-plan-who { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 13px; color: var(--muted); }
.fx-plan-title { margin: 0; font-size: 17px; font-weight: 750; letter-spacing: -0.01em; overflow-wrap: anywhere; }
.fx-plan-note { margin: 0; font-size: 14px; line-height: 1.5; color: var(--text); display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.fx-plan-note.is-full { display: block; -webkit-line-clamp: unset; }
.fx-plan-facts { margin: 0; font-size: 13.5px; color: var(--muted); }
.fx-plan-facts strong { color: var(--text); }
.fx-plan .fx-btn-block { margin-top: 4px; }
.fx-model { position: relative; display: flex; align-items: center; gap: 10px; padding: 8px 10px 8px 0; flex-wrap: wrap; }
.fx-model + .fx-model::before, .fx-list > * + .fx-model::before { content: ""; position: absolute; top: 0; left: 14px; right: 14px; border-top: 1px solid var(--border); }
.fx-model-main { flex: 1 1 200px; min-width: 0; display: flex; flex-direction: column; gap: 4px; padding: 6px 14px; min-height: 44px; justify-content: center;
  background: transparent; border: 0; color: var(--text); font: inherit; text-align: left; cursor: pointer; border-radius: 10px; }
.fx-model-main:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.fx-model-actions { display: flex; gap: 8px; padding-left: 14px; }
.fx-btn-sm { min-height: 40px; padding: 8px 14px; font-size: 14px; border-radius: 10px; }
.fx-ellipsis { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
.fx-ask { display: flex; flex-direction: column; align-items: center; gap: 10px; }
.fx-ask-text { margin: 0; font-size: 14px; color: var(--muted); }
.fx-ask-text q { color: var(--text); font-weight: 600; quotes: "“" "”"; }
.fx-ask.is-compact { flex-direction: row; justify-content: space-between; flex-wrap: wrap; width: 100%; }
.fx-home-foot { display: flex; flex-direction: column; align-items: center; gap: 12px; padding-top: 6px; }
.fx-linkbtn { display: inline-flex; align-items: center; gap: 6px; min-height: 44px; padding: 0 6px; border: 0; background: transparent; color: var(--text);
  font: inherit; font-size: 14px; font-weight: 600; text-decoration: underline; text-underline-offset: 3px; text-decoration-color: color-mix(in srgb, var(--text) 35%, transparent); cursor: pointer; }
.fx-linkbtn.is-left { align-self: flex-start; }
.fx-linkbtn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 6px; }
.fx-empty.is-board { padding: 34px 22px; gap: 10px; }
.fx-empty.is-board > span { max-width: 380px; line-height: 1.5; }
.fx-empty-mark { width: 56px; height: 56px; border-radius: 16px; display: grid; place-items: center; margin-bottom: 4px;
  background: var(--surface-2, var(--surface)); color: var(--muted); }
.fx-strong { color: var(--text); font-weight: 650; }

/* plan review */
.fx-changed { margin-left: 8px; padding: 1px 7px; border-radius: 99px; font-size: 11px; font-weight: 700; vertical-align: 1px;
  background: color-mix(in srgb, #ff783c 18%, var(--surface-2, var(--surface))); color: var(--text); }
.fx-more { border-radius: 14px; }
.fx-more > summary { cursor: pointer; min-height: 44px; display: flex; align-items: center; padding: 0 4px; font-size: 14.5px; font-weight: 650; }
.fx-more > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 8px; }
.fx-samples { display: flex; flex-direction: column; gap: 12px; }
.fx-param .fx-select, .fx-param .fx-input { width: 100%; }

/* run page */
.fx-statusline { display: flex; flex-direction: column; gap: 10px; }
.fx-statusline-text { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
.fx-actionbar { display: flex; flex-direction: column; gap: 10px; }
.fx-wrap { flex-wrap: wrap; } .fx-nowrap { flex-wrap: nowrap; }
.fx-seg.is-small button { min-height: 36px; font-size: 13px; padding: 4px 10px; }
.fx-seg button:disabled { opacity: .45; cursor: not-allowed; }
.fx-compare-cols.is-one { grid-template-columns: 1fr !important; }
.fx-verdict { display: flex; align-items: center; gap: 10px; width: 100%; min-height: 52px; padding: 10px 12px; border: 0; border-radius: 12px;
  background: var(--surface-2, var(--surface)); color: var(--text); font: inherit; text-align: left; cursor: pointer; }
.fx-verdict-line { flex: 1; min-width: 0; font-size: 14.5px; font-weight: 600; }
.fx-verdict:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.fx-run.is-static { cursor: default; flex-wrap: wrap; }
@media (hover: hover) { .fx-run.is-static:hover { background: transparent; } }
.fx-datarow { background: var(--surface); border-radius: 14px; }
.fx-details > summary { cursor: pointer; min-height: 28px; }
.fx-details[open] > summary { margin-bottom: 4px; }
.fx-audit.is-plain { background: transparent; }
.fx-audit.is-plain > li { padding: 10px 0; }

/* list rows */
.fx-list { display: flex; flex-direction: column; background: var(--surface); border-radius: 14px; overflow: hidden; }
.fx-run { position: relative; display: flex; gap: 12px; align-items: center; width: 100%; min-height: 56px; padding: 13px 14px;
  background: transparent; border: 0; color: var(--text); font: inherit; text-align: left; cursor: pointer; }
.fx-run + .fx-run::before { content: ""; position: absolute; top: 0; left: 14px; right: 14px; border-top: 1px solid var(--border); }
@media (hover: hover) { .fx-run:hover { background: var(--hover-wash, color-mix(in srgb, var(--text) 4%, transparent)); } }
.fx-run-main { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 4px; }
.fx-run-title { font-weight: 650; font-size: 15px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fx-run-meta { font-size: 12.5px; color: var(--muted); display: flex; gap: 4px 10px; flex-wrap: wrap; align-items: center; }
.fx-run-chev { color: var(--muted); flex: none; }
.fx-bar { height: 6px; border-radius: 99px; background: color-mix(in srgb, var(--text) 10%, transparent); overflow: hidden; }
.fx-bar > i { display: block; height: 100%; background: var(--fx-live); border-radius: 99px; transition: width .5s ease; }
.fx-bar.is-big { height: 10px; }
.fx-bar.is-indeterminate > i { width: 30% !important; animation: fx-slide 1.4s ease-in-out infinite; }
@keyframes fx-slide { from { transform: translateX(-100%); } to { transform: translateX(340%); } }

/* empty */
.fx-empty { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 6px; padding: 26px 18px; color: var(--muted);
  background: var(--surface); border-radius: 14px; font-size: 14px; }
.fx-empty strong { color: var(--text); font-size: 15px; }

/* wizard */
.fx-steps { display: flex; gap: 6px; padding-top: 4px; }
.fx-steps li { list-style: none; flex: 1; display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted); font-weight: 600; min-width: 0; }
.fx-steps li span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fx-steps li::before { content: ""; height: 4px; border-radius: 99px; background: color-mix(in srgb, var(--text) 12%, transparent); }
.fx-steps li.is-done::before { background: var(--text); }
.fx-steps li.is-now { color: var(--text); }
.fx-steps li.is-now::before { background: linear-gradient(90deg, #ff783c, #ff5a78); }
.fx-steps ol { display: contents; }
.fx-q { margin: 0; font-size: 21px; font-weight: 750; letter-spacing: -0.02em; }
.fx-seg { display: flex; gap: 2px; padding: 3px; border-radius: 12px; background: var(--surface-2, var(--surface)); box-shadow: inset 0 0 0 1px var(--border); overflow-x: auto; }
.fx-seg button { flex: 1 0 auto; min-height: 40px; padding: 6px 12px; border: 0; border-radius: 9px; background: transparent; color: var(--muted);
  font-family: var(--font); font-size: 14px; font-weight: 650; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 6px; }
.fx-seg button[aria-selected="true"], .fx-seg button[aria-pressed="true"] { background: var(--bg); color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,.16); }
.fx-picks { display: flex; flex-direction: column; gap: 8px; }
.fx-pick { position: relative; display: flex; gap: 12px; align-items: flex-start; width: 100%; padding: 14px; border-radius: 14px; text-align: left;
  background: var(--surface); border: 0; box-shadow: inset 0 0 0 1px var(--border); color: var(--text); font: inherit; cursor: pointer; }
.fx-pick[aria-pressed="true"], .fx-pick[aria-checked="true"] { box-shadow: inset 0 0 0 2px var(--text); background: var(--sel-fill, var(--surface)); }
.fx-pick:disabled { cursor: not-allowed; opacity: .6; }
.fx-pick-main { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.fx-pick-title { font-weight: 700; font-size: 15.5px; }
.fx-pick-radio { width: 22px; height: 22px; border-radius: 50%; flex: none; margin-top: 1px; box-shadow: inset 0 0 0 2px var(--border);
  display: grid; place-items: center; color: var(--bg); }
.fx-pick[aria-pressed="true"] .fx-pick-radio, .fx-pick[aria-checked="true"] .fx-pick-radio { background: var(--text); box-shadow: none; }
.fx-drop { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; min-height: 150px; padding: 18px;
  border-radius: 14px; border: 2px dashed var(--border); background: var(--surface); text-align: center; cursor: pointer; color: var(--muted); font-size: 14px; }
.fx-drop.is-over { border-color: var(--text); background: var(--surface-2, var(--surface)); }
.fx-drop strong { color: var(--text); font-size: 15px; }
.fx-drop input { position: absolute; width: 1px; height: 1px; opacity: 0; }
.fx-input, .fx-textarea, .fx-select { display: block; width: 100%; min-height: 44px; padding: 10px 12px; border-radius: 10px;
  background: var(--bg); color: var(--text); border: 1px solid var(--border); outline: none; font-family: var(--font); font-size: 16px; }
.fx-textarea { min-height: 160px; resize: vertical; font-family: var(--mono, ui-monospace, Menlo, monospace); font-size: 13px; line-height: 1.5; }
.fx-input:focus, .fx-textarea:focus, .fx-select:focus { border-color: var(--focus-edge, color-mix(in srgb, var(--text) 45%, var(--border))); }
.fx-input.is-bad { border-color: var(--fx-bad); }
.fx-field { display: flex; flex-direction: column; gap: 6px; }
.fx-label { font-size: 14.5px; font-weight: 650; }
.fx-help { font-size: 13px; color: var(--muted); line-height: 1.45; margin: 0; }
.fx-err { font-size: 13px; color: var(--fx-bad); margin: 0; }
.fx-params { display: flex; flex-direction: column; gap: 0; background: var(--surface); border-radius: 14px; }
.fx-param { display: grid; grid-template-columns: 1fr auto; gap: 4px 14px; align-items: center; padding: 14px; }
.fx-param + .fx-param { border-top: 1px solid var(--border); }
.fx-param .fx-help { grid-column: 1 / -1; }
.fx-param .fx-err { grid-column: 1 / -1; }
.fx-param-ctl { width: 150px; }
.fx-stepper { display: flex; align-items: center; border-radius: 10px; box-shadow: inset 0 0 0 1px var(--border); background: var(--bg); }
.fx-stepper button { width: 40px; height: 42px; border: 0; background: transparent; color: var(--text); font-size: 20px; cursor: pointer; border-radius: 10px; }
.fx-stepper button:disabled { opacity: .3; cursor: not-allowed; }
.fx-stepper input { width: 100%; min-width: 0; text-align: center; border: 0; background: transparent; color: var(--text); font: inherit; font-size: 16px; font-weight: 650; height: 42px; }
.fx-stepper input:focus { outline: none; }
.fx-errors { margin: 0; padding: 0; list-style: none; max-height: 220px; overflow: auto; display: flex; flex-direction: column; gap: 4px; font-size: 13px; }
.fx-errors li { display: flex; gap: 10px; }
.fx-errors b { flex: none; font-variant-numeric: tabular-nums; min-width: 58px; }
.fx-foot { position: sticky; bottom: 0; z-index: 4; display: flex; gap: 10px; padding: 12px 0 max(12px, var(--mobius-safe-bottom, 0px));
  background: linear-gradient(to top, var(--bg) 75%, transparent); }
.fx-foot .fx-btn { flex: 1; }
.fx-foot .fx-btn-secondary { flex: 0 0 auto; }
.fx-example { margin: 0; padding: 10px 12px; border-radius: 10px; background: var(--surface-2, var(--surface)); font-family: var(--mono, ui-monospace, Menlo, monospace);
  font-size: 12px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.5; }
.fx-chat { display: flex; flex-direction: column; gap: 6px; }
.fx-bubble { padding: 8px 12px; border-radius: 12px; font-size: 13.5px; line-height: 1.45; max-width: 92%; overflow-wrap: anywhere; white-space: pre-wrap; }
.fx-bubble.is-user { align-self: flex-end; background: var(--surface-2, var(--surface)); }
.fx-bubble.is-assistant { align-self: flex-start; background: color-mix(in srgb, var(--accent) 8%, var(--surface)); }

/* review */
.fx-kv { display: flex; flex-direction: column; margin: 0; }
.fx-kv-row { display: flex; justify-content: space-between; gap: 16px; padding: 10px 0; font-size: 14.5px; }
.fx-kv-row + .fx-kv-row { border-top: 1px solid var(--border); }
.fx-kv dt { color: var(--muted); flex: none; }
.fx-kv dd { margin: 0; text-align: right; overflow-wrap: anywhere; min-width: 0; font-weight: 550; font-variant-numeric: tabular-nums; }
.fx-cost { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.fx-cost strong { font-size: 32px; font-weight: 750; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.fx-check { display: flex; gap: 10px; align-items: flex-start; font-size: 14.5px; line-height: 1.45; cursor: pointer; }
.fx-check input { width: 22px; height: 22px; margin: 0; flex: none; accent-color: var(--text); }

/* run page */
.fx-stats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
@media (min-width: 560px) { .fx-stats { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.fx-stat { background: var(--surface); border-radius: 12px; padding: 10px 12px; display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.fx-stat small { font-size: 12px; color: var(--muted); }
.fx-stat strong { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fx-phase { display: flex; gap: 4px; margin: 0; padding: 0; }
.fx-phase li { list-style: none; flex: 1; display: flex; flex-direction: column; gap: 5px; font-size: 11.5px; font-weight: 600; color: var(--muted); min-width: 0; }
.fx-phase li span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fx-phase li::before { content: ""; height: 4px; border-radius: 99px; background: color-mix(in srgb, var(--text) 12%, transparent); }
.fx-phase li.is-done::before { background: var(--fx-ok); }
.fx-phase li.is-now { color: var(--text); }
.fx-phase li.is-now::before { background: var(--fx-live); }
.fx-phase li.is-bad::before { background: var(--fx-bad); }
.fx-chart { margin: 0; display: flex; flex-direction: column; gap: 8px; }
.fx-chart-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.fx-chart-plot { height: 220px; }
.fx-chart.is-small .fx-chart-plot { height: 120px; }
.fx-chart-empty { display: grid; place-items: center; min-height: 140px; padding: 16px; text-align: center; color: var(--muted); font-size: 14px;
  border-radius: 12px; background: var(--surface-2, var(--surface)); }
.fx-chart-delta { font-size: 12.5px; color: var(--muted); font-weight: 600; }
.fx-legend { display: flex; gap: 6px 16px; flex-wrap: wrap; font-size: 13px; color: var(--muted); }
.fx-legend span { display: inline-flex; align-items: center; gap: 6px; }
.fx-legend strong { color: var(--text); font-variant-numeric: tabular-nums; }
.fx-legend i { width: 16px; height: 3px; border-radius: 2px; display: inline-block; }
.fx-legend i.is-dashed { background-image: linear-gradient(90deg, currentColor 60%, transparent 60%) !important; background-size: 6px 3px; color: var(--fx-series-2); background-color: transparent !important; }
.fx-tip { display: flex; flex-direction: column; gap: 4px; min-width: 150px; padding: 8px 10px; border-radius: 10px; background: var(--surface);
  box-shadow: 0 6px 22px rgba(0,0,0,.18), inset 0 0 0 1px var(--border); font-size: 12.5px; color: var(--text); }
.fx-tip b { color: var(--muted); font-weight: 600; }
.fx-tip span { display: flex; align-items: center; gap: 6px; }
.fx-tip span strong { margin-left: auto; font-variant-numeric: tabular-nums; }
.fx-tip i { width: 8px; height: 8px; border-radius: 50%; }
.fx-events { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; max-height: 320px; overflow: auto; }
.fx-events li { display: flex; gap: 12px; padding: 8px 0; font-size: 13.5px; line-height: 1.45; }
.fx-events li + li { border-top: 1px solid var(--border); }
.fx-events time { color: var(--muted); flex: none; font-variant-numeric: tabular-nums; min-width: 44px; font-size: 12.5px; padding-top: 1px; }
.fx-events li.is-warn span { color: var(--fx-wait); } .fx-events li.is-error span { color: var(--fx-bad); }
.fx-compare { display: flex; flex-direction: column; gap: 14px; }
.fx-compare-row { display: flex; flex-direction: column; gap: 8px; }
.fx-compare-cols { display: grid; grid-template-columns: 1fr; gap: 8px; }
@media (min-width: 620px) { .fx-compare-cols { grid-template-columns: 1fr 1fr; } }
.fx-answer { padding: 10px 12px; border-radius: 12px; background: var(--surface-2, var(--surface)); display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.fx-answer.is-tuned { background: color-mix(in srgb, var(--fx-series-2) 10%, var(--surface-2, var(--surface))); }
.fx-answer small { font-size: 12px; color: var(--muted); font-weight: 650; }
.fx-answer p { margin: 0; font-size: 14px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 240px; overflow-y: auto; overscroll-behavior: contain; }
.fx-pubsteps { display: flex; flex-direction: column; gap: 10px; margin: 0; padding: 0; }
.fx-pubsteps li { list-style: none; display: flex; gap: 10px; align-items: flex-start; font-size: 14px; color: var(--muted); }
.fx-pubsteps li i { width: 22px; height: 22px; margin-top: -1px; border-radius: 50%; flex: none; display: grid; place-items: center; box-shadow: inset 0 0 0 2px var(--border); }
.fx-pubsteps li.is-done { color: var(--text); } .fx-pubsteps li.is-done i { background: var(--fx-ok); box-shadow: none; color: #fff; }
.fx-pubsteps li.is-now { color: var(--text); font-weight: 650; } .fx-pubsteps li.is-now i { box-shadow: inset 0 0 0 2px var(--fx-live); }
.fx-spin { display: inline-flex; align-items: center; gap: 8px; color: var(--muted); font-size: 14px; }
.fx-spin i { width: 16px; height: 16px; border-radius: 50%; border: 2px solid color-mix(in srgb, var(--text) 18%, transparent); border-top-color: var(--text); animation: fx-rot .8s linear infinite; }
@keyframes fx-rot { to { transform: rotate(360deg); } }


/* eval bars */
.fx-evbars { display: flex; flex-direction: column; gap: 14px; }
.fx-evbar { display: flex; flex-direction: column; gap: 4px; font-size: 14px; }
.fx-evbar-track { height: 8px; border-radius: 99px; background: color-mix(in srgb, var(--text) 8%, transparent); overflow: hidden; }
.fx-evbar-track i { display: block; height: 100%; border-radius: 99px; }

/* audit */
.fx-audit { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; background: var(--surface); border-radius: 14px; }
.fx-audit > li { padding: 12px 14px; display: flex; flex-direction: column; gap: 4px; }
.fx-audit > li + li { border-top: 1px solid var(--border); }
.fx-audit-what { font-size: 14.5px; font-weight: 600; overflow-wrap: anywhere; }
.fx-audit-meta { font-size: 12.5px; color: var(--muted); display: flex; gap: 4px 10px; flex-wrap: wrap; align-items: center; }
.fx-audit details summary { cursor: pointer; font-size: 12.5px; color: var(--muted); }
.fx-audit details .fx-kv-row { font-size: 13px; padding: 6px 0; }

/* sheet */
.fx-sheet { box-sizing: border-box; width: 100%; max-width: min(520px, 100%); max-height: 88dvh; margin: auto auto 0; padding: 0; border: 0;
  border-radius: 18px 18px 0 0; background: var(--surface); color: var(--text); overflow-y: auto; overscroll-behavior: contain; box-shadow: 0 -8px 32px rgba(0,0,0,.3); }
.fx-sheet.is-wide { max-width: min(760px, 100%); }
@media (min-width: 760px) { .fx-sheet { margin: auto; border-radius: 18px; } }
.fx-sheet::backdrop { background: rgba(0,0,0,.5); }
.fx-sheet-inner { padding: 18px 20px max(20px, var(--mobius-safe-bottom, 0px)); display: flex; flex-direction: column; gap: 12px; }
.fx-sheet-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.fx-sheet-title { margin: 0; font-size: 18px; font-weight: 750; letter-spacing: -0.01em; }
.fx-sheet-actions { display: flex; gap: 8px; margin-top: 6px; }
.fx-sheet-actions .fx-btn { flex: 1; }

@media (max-width: 420px) { .fx-param { grid-template-columns: 1fr; } .fx-param-ctl { width: 100%; } }

/* end-of-run report: verdict, version to publish, sample answers */
.fx-rv { --tone: var(--muted); display: flex; gap: 12px; align-items: flex-start; flex-wrap: wrap; padding: 14px 16px; border-radius: 14px;
  background: color-mix(in srgb, var(--tone) 10%, var(--surface)); box-shadow: inset 3px 0 0 var(--tone); }
.fx-rv.is-ok { --tone: var(--fx-ok); } .fx-rv.is-wait { --tone: var(--fx-wait); }
.fx-rv.is-attention { --tone: var(--fx-series-2); } .fx-rv.is-bad { --tone: var(--fx-bad); }
.fx-rv-main { flex: 1 1 260px; min-width: 0; display: flex; flex-direction: column; gap: 4px; }
.fx-rv-kicker { font-size: 12px; font-weight: 700; letter-spacing: .02em; text-transform: uppercase; color: var(--muted); }
.fx-rv-line { margin: 0; font-size: 15.5px; font-weight: 650; line-height: 1.4; }
.fx-rv-tip { margin: 0; font-size: 14px; line-height: 1.45; color: var(--muted); }
.fx-rv-head { margin: 0; font-size: 18px; font-weight: 750; letter-spacing: -0.01em; line-height: 1.3; }
.fx-rv .fx-rv-line { font-weight: 500; font-size: 15px; }
.fx-report { display: flex; flex-direction: column; gap: 12px; }
.fx-report-rec { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; padding: 12px 16px; border-radius: 14px; background: var(--surface); box-shadow: inset 0 0 0 1px var(--border); }
.fx-report-rec .fx-grow { display: flex; flex-direction: column; gap: 2px; min-width: 0; flex: 1 1 200px; }
.fx-report-samples { display: flex; flex-direction: column; gap: 10px; padding: 14px 16px; border-radius: 14px; background: var(--surface); box-shadow: inset 0 0 0 1px var(--border); }
.fx-report-samples .fx-h3 { margin: 0; }
.fx-report-samples .fx-run-title { white-space: normal; overflow: visible; text-overflow: clip; }
.fx-report-sample { display: flex; flex-direction: column; gap: 8px; padding-top: 10px; border-top: 1px solid var(--border); }
.fx-report-sample .fx-bubble { max-height: 150px; overflow-y: auto; overscroll-behavior: contain; }
.fx-report-sample .fx-answer p { max-height: 200px; }
.fx-answer.is-missing p { color: var(--muted); font-style: italic; }
.fx-expected { background: color-mix(in srgb, var(--fx-ok) 9%, var(--surface-2, var(--surface))); }

@media (prefers-reduced-motion: reduce) {
  .fx-bar > i, .fx-btn { transition: none; }
  .fx-bar.is-indeterminate > i { animation: none; width: 100% !important; opacity: .4; }
  .fx-spin i { animation-duration: 2.4s; }
}
/* data doctor: data check card, findings sheet, written-example review (ui/DataDoctor.jsx) */
.fx-dc { --tone: var(--fx-ok); display: flex; flex-direction: column; gap: 8px; padding: 14px 16px; border-radius: 14px;
  background: color-mix(in srgb, var(--tone) 8%, var(--surface)); box-shadow: inset 3px 0 0 var(--tone); }
.fx-dc.is-warn { --tone: var(--fx-wait); } .fx-dc.is-bad { --tone: var(--fx-bad); }
.fx-dc-head { display: flex; align-items: center; gap: 10px; }
.fx-dc-icon { flex: none; width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; color: var(--tone);
  background: color-mix(in srgb, var(--tone) 16%, var(--surface)); }
.fx-dc-kicker { font-size: 12px; font-weight: 700; letter-spacing: .02em; text-transform: uppercase; color: var(--muted); }
.fx-dc-line { margin: 0; font-size: 15px; font-weight: 650; line-height: 1.35; overflow-wrap: anywhere; }
.fx-dc-size, .fx-dc-note { margin: 0; font-size: 13px; line-height: 1.45; color: var(--muted); }
.fx-dc .fx-linkbtn { min-height: 40px; padding: 0; font-size: 14px; }
.fx-dc-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.fx-dc-item { --tone: var(--border); display: flex; flex-direction: column; gap: 8px; padding: 12px 14px; border-radius: 12px; background: var(--surface);
  box-shadow: inset 3px 0 0 var(--tone), inset 0 0 0 1px var(--border); }
.fx-dc-item.is-bad { --tone: var(--fx-bad); } .fx-dc-item.is-warn { --tone: var(--fx-wait); } .fx-dc-item.is-ok { --tone: var(--fx-ok); }
.fx-dc-item.is-muted { opacity: .6; }
.fx-dc-item > .fx-badge { align-self: flex-start; }
.fx-dc-title { font-size: 15px; }
.fx-dc-rows > summary { cursor: pointer; min-height: 32px; display: flex; align-items: center; font-size: 13px; color: var(--accent); }
.fx-dc-rows[open] { display: flex; flex-direction: column; gap: 10px; }
.fx-dc-ex, .fx-dc-group { display: flex; flex-direction: column; gap: 6px; padding-top: 8px; border-top: 1px solid var(--border); }
.fx-dc-ex .fx-bubble, .fx-dc-group .fx-bubble { max-height: 160px; overflow-y: auto; overscroll-behavior: contain; }
.fx-dc-ex-note { font-size: 12px; font-weight: 650; color: var(--muted); }
.fx-dc-chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); overflow-wrap: anywhere; }
.fx-dc-chip i { flex: none; width: 7px; height: 7px; border-radius: 50%; background: var(--fx-ok); }
.fx-dc-chip.is-warn i { background: var(--fx-wait); } .fx-dc-chip.is-bad i { background: var(--fx-bad); }
.fx-textarea.is-short { min-height: 90px; }
.fx-chat.is-preview .fx-bubble { max-height: 132px; overflow-y: auto; overscroll-behavior: contain; }
`
