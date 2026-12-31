package datarsi

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func renderWhiteBoxMarkdown(sb *strings.Builder, suite TrajectoryAuditSuite) {
	hasWB := false
	for _, c := range suite.Campaigns {
		if c.WhiteBox != nil && len(c.WhiteBox.Steps) > 0 {
			hasWB = true
			break
		}
	}
	if !hasWB {
		return
	}
	sb.WriteString("\n## 4. White-Box Causal Trajectory & Structural Deltas\n\n")
	for _, c := range suite.Campaigns {
		wb := c.WhiteBox
		if wb == nil || len(wb.Steps) == 0 {
			continue
		}
		sb.WriteString(fmt.Sprintf("### `%s` (regime=`%s`, champ=%.2fx, peak_quick=%.2fx)\n\n",
			c.CampaignID, firstNonEmpty(wb.DominantRegime, "unknown"), wb.ConfirmedOrChampSpeedup, wb.PeakQuickSpeedup))
		sb.WriteString("| Seq | Parent | Purpose/Verdict | Speedup (ΔPar) | Regs/Spills (Δ) | Topology & Code Delta | Injected Refs | Role |\n")
		sb.WriteString("|---:|---|---|---:|---:|---|---|---|\n")
		for _, st := range wb.Steps {
			par := st.ParentID
			if par != "" && par != "root" && strings.HasPrefix(par, c.CampaignID+"-") {
				par = strings.TrimPrefix(par, c.CampaignID+"-")
			}
			spStr := "-"
			if st.SpeedupVsRoot > 0 {
				if st.DeltaVsParentPct != 0 {
					spStr = fmt.Sprintf("%.2fx (%+.1f%%)", st.SpeedupVsRoot, st.DeltaVsParentPct)
				} else {
					spStr = fmt.Sprintf("%.2fx", st.SpeedupVsRoot)
				}
			}
			rsStr := "-"
			if st.NRegs != nil || st.NSpills != nil {
				rVal, sVal := "?", "?"
				if st.NRegs != nil {
					rVal = strconv.Itoa(*st.NRegs)
				}
				if st.NSpills != nil {
					sVal = strconv.Itoa(*st.NSpills)
				}
				if st.DeltaSpills != nil && *st.DeltaSpills != 0 {
					rsStr = fmt.Sprintf("%s/%s (%+d)", rVal, sVal, *st.DeltaSpills)
				} else {
					rsStr = fmt.Sprintf("%s/%s", rVal, sVal)
				}
			}
			topoDelta := st.Structure.ParallelTopology
			if len(st.StructuralDelta) > 0 {
				d := st.StructuralDelta
				if len(d) > 3 {
					d = d[:3]
				}
				topoDelta = strings.TrimSpace(topoDelta + "; " + strings.Join(d, ", "))
			}
			topoDelta = strings.ReplaceAll(clipText(topoDelta, 72), "|", "\\|")
			inj := "-"
			if len(st.InjectedRefs) > 0 {
				short := make([]string, 0, len(st.InjectedRefs))
				for _, r := range st.InjectedRefs {
					r = strings.TrimPrefix(r, "karsi::")
					if len(r) > 34 {
						r = verify.ClipHead(r, 34) + "..."
					}
					short = append(short, r)
				}
				inj = strings.ReplaceAll(strings.Join(short, ", "), "|", "\\|")
			}
			sb.WriteString(fmt.Sprintf("| s%02d | `%s` | `%s/%s` | %s | %s | %s | %s | `%s` |\n",
				st.Seq, firstNonEmpty(par, "-"), st.Purpose, st.Verdict, spStr, rsStr, firstNonEmpty(topoDelta, "-"), inj, st.CausalRole))
		}
		sb.WriteString("\n")
	}
	if len(suite.InjectedAttribution) > 0 {
		sb.WriteString("## 5. Injected Knowledge & Hint Causal Attribution\n\n")
		sb.WriteString("| Ref | Kind | Exposures | Gains | Spill Drops (>=256B) | Regress/Fail | Best ΔPar % |\n")
		sb.WriteString("|---|---|---:|---:|---:|---:|---:|\n")
		for _, a := range suite.InjectedAttribution {
			sb.WriteString(fmt.Sprintf("| `%s` | `%s` | %d | %d | %d | %d | %+.1f%% |\n",
				strings.ReplaceAll(a.Ref, "|", "\\|"), a.Kind, a.ExposureSteps, a.GainSteps, a.SpillDropSteps, a.RegressionOrFailSteps, a.BestDeltaVsParentPct))
		}
		sb.WriteString("\n")
	}
}

// RenderTrajectoryAuditHTML renders a self-contained single-file interactive white-box trajectory inspector.
func RenderTrajectoryAuditHTML(suite TrajectoryAuditSuite) string {
	raw, err := json.Marshal(suite)
	if err != nil {
		raw = []byte(`{"campaigns":[],"injected_attribution":[]}`)
	}
	// Safely escape </ so embedded JSON cannot terminate the script element.
	safeJSON := strings.ReplaceAll(string(raw), "</", `<\/`)
	safeJSON = strings.ReplaceAll(safeJSON, "\u2028", `\u2028`)
	safeJSON = strings.ReplaceAll(safeJSON, "\u2029", `\u2029`)

	return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trajectory White-Box Inspector</title>
<style>
:root {
  --bg: #f4f5f6;
  --surface: #ffffff;
  --ink: #18181b;
  --muted: #52525b;
  --border: #d4d4d8;
  --border-soft: #e4e4e7;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
  --accent-ink: #115e59;
  --warn-ink: #92400e;
  --warn-bg: #fef3c7;
  --bad-ink: #991b1b;
  --bad-bg: #fee2e2;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 14px; line-height: 1.5; }
button, select { font: inherit; color: var(--ink); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

header.topbar {
  position: sticky; top: 0; z-index: 10;
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 12px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: space-between;
  max-width: 100%; overflow-x: hidden;
}
header.topbar h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.01em; min-width: 0; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; max-width: 100%; flex: 1 1 auto; justify-content: flex-end; }
.filter-btn {
  min-height: 44px; min-width: 44px; padding: 0 12px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--surface); color: var(--ink);
  cursor: pointer; font-size: 13px; font-weight: 500; max-width: 100%; white-space: nowrap;
}
@media (hover: hover) and (pointer: fine) {
  .filter-btn:hover { background: var(--bg); }
  tbody tr.step-row:hover { background: #fafafa; }
}
.filter-btn.active { background: var(--accent); border-color: var(--accent); color: #ffffff; }
select#camp-select {
  min-height: 44px; padding: 0 10px; border-radius: 6px; font-size: 16px;
  border: 1px solid var(--border); background: var(--surface); min-width: 0; width: 100%; max-width: 340px; flex: 1 1 220px;
}
@media (max-width: 640px) {
  .controls { justify-content: flex-start; width: 100%; }
  select#camp-select { max-width: 100%; flex-basis: 100%; }
  .filter-btn { font-size: 12px; padding: 0 10px; }
}

main { max-width: 1440px; margin: 0 auto; padding: 16px 20px 40px; display: flex; flex-direction: column; gap: 16px; }
.kpi-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 4px;
}
.kpi { padding: 12px 16px; border-right: 1px solid var(--border-soft); border-bottom: 1px solid var(--border-soft); }
.kpi .label { font-size: 12px; color: var(--muted); }
.kpi .value { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; }

.grid-main { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(320px, 0.85fr); gap: 16px; align-items: start; }
@media (max-width: 1024px) { .grid-main { grid-template-columns: 1fr; } }

section.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
section.panel > .panel-head {
  padding: 10px 14px; border-bottom: 1px solid var(--border-soft);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
section.panel > .panel-head h2 { margin: 0; font-size: 14px; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); align-items: center; }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.dot-swatch { width: 10px; height: 10px; display: inline-block; border-radius: 50%; }
.sq-swatch { width: 10px; height: 10px; display: inline-block; }
.tr-swatch { width: 0; height: 0; border-left: 5px solid transparent; border-right: 5px solid transparent; border-bottom: 10px solid var(--muted); display: inline-block; }

.svg-wrap { width: 100%; padding: 8px 12px 12px; }
svg#phase-svg { width: 100%; height: auto; display: block; }

.inspector-body { padding: 14px; display: flex; flex-direction: column; gap: 12px; }
.kv-row { display: grid; grid-template-columns: 112px 1fr; gap: 8px; font-size: 13px; border-bottom: 1px solid var(--border-soft); padding-bottom: 6px; }
.kv-row .k { color: var(--muted); font-size: 12px; }
.pill {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 12px;
  font-family: var(--mono); background: var(--bg); border: 1px solid var(--border-soft); margin: 0 4px 4px 0;
}
.pill.accent { background: var(--accent-soft); border-color: #99f6e4; color: var(--accent-ink); }
.pill.warn { background: var(--warn-bg); border-color: #fcd34d; color: var(--warn-ink); }
.pill.bad { background: var(--bad-bg); border-color: #fca5a5; color: var(--bad-ink); }

pre.diff {
  margin: 0; padding: 10px 12px; background: #18181b; color: #f4f4f5;
  font-family: var(--mono); font-size: 12px; line-height: 1.45; overflow-x: auto; border-radius: 4px; max-height: 260px;
}
pre.diff .add { color: #5eead4; }
pre.diff .rem { color: #fca5a5; }

.case-bars { display: flex; flex-direction: column; gap: 6px; }
.case-bar-row { display: grid; grid-template-columns: 64px 1fr 68px; gap: 8px; align-items: center; font-size: 12px; font-variant-numeric: tabular-nums; }
.bar-track { height: 10px; background: var(--border-soft); border-radius: 2px; overflow: hidden; }
.bar-fill { height: 100%; background: var(--accent); }

.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border-soft); vertical-align: top; }
th { font-size: 12px; color: var(--muted); font-weight: 600; background: #fafafa; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tbody tr.step-row { cursor: pointer; }
tbody tr.step-row.selected { background: var(--accent-soft); }
.mono { font-family: var(--mono); font-size: 12px; }
.muted { color: var(--muted); }
</style>
</head>
<body>
<header class="topbar">
  <h1>Trajectory White-Box Inspector</h1>
  <div class="controls">
    <button class="filter-btn active" data-filter="all" type="button">All</button>
    <button class="filter-btn" data-filter="high" type="button">Confirmed &ge;95x</button>
    <button class="filter-btn" data-filter="low" type="button">Plateau &lt;60x</button>
    <button class="filter-btn" data-filter="void" type="button">Void Cutoff</button>
    <select id="camp-select" aria-label="Campaign"></select>
  </div>
</header>
<main>
  <div class="kpi-strip" id="kpi-strip"></div>
  <div class="grid-main">
    <section class="panel">
      <div class="panel-head">
        <h2>Physical Phase Map (Spills vs Speedup)</h2>
        <div class="legend" data-ui-content="chart-legend">
          <span class="legend-item"><span class="dot-swatch" style="background:#0f766e"></span>split_kv_2stage</span>
          <span class="legend-item"><span class="sq-swatch" style="background:#52525b"></span>single_cta_fused</span>
          <span class="legend-item"><span class="tr-swatch"></span>two_pass_materialized</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg id="phase-svg" viewBox="0 0 760 400" role="img" aria-label="Physical phase map of register spills versus speedup"></svg>
      </div>
    </section>
    <section class="panel">
      <div class="panel-head">
        <h2 id="inspector-title">Step Inspector</h2>
        <span class="mono muted" id="inspector-seq"></span>
      </div>
      <div class="inspector-body" id="inspector-body"></div>
    </section>
  </div>

  <section class="panel">
    <div class="panel-head">
      <h2>Step Causal DAG</h2>
      <span class="mono muted" id="dag-meta" data-ui-content="data-summary"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Seq</th>
            <th>Parent</th>
            <th>Purpose / Verdict</th>
            <th class="num">Speedup</th>
            <th class="num">ΔPar</th>
            <th class="num">Regs / Spills</th>
            <th>Topology &amp; Structural Delta</th>
            <th>Injected Refs</th>
            <th>Role</th>
          </tr>
        </thead>
        <tbody id="dag-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Injected Knowledge &amp; Hint Causal Attribution</h2>
      <span class="mono muted" id="attr-scope" data-ui-content="data-summary"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Ref</th>
            <th>Kind</th>
            <th class="num">Exposures</th>
            <th class="num">Gains</th>
            <th class="num">Spill Drops</th>
            <th class="num">Regress/Fail</th>
            <th class="num">Best ΔPar</th>
          </tr>
        </thead>
        <tbody id="attr-tbody"></tbody>
      </table>
    </div>
  </section>
</main>
<script id="audit-data" type="application/json">` + safeJSON + `</script>
<script>
(function(){
  const DATA = JSON.parse(document.getElementById("audit-data").textContent);
  const CAMPS = (DATA.campaigns || []).filter(c => c.white_box && (c.white_box.steps || []).length > 0);
  let activeFilter = "all";
  let activeCampID = CAMPS.length ? CAMPS[0].campaign_id : "";
  let selectedStepKey = "";

  const $ = id => document.getElementById(id);
  const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));

  function campMatches(c) {
    const wb = c.white_box || {};
    const sp = wb.confirmed_or_champ_speedup || 0;
    if (activeFilter === "high") return sp >= 95;
    if (activeFilter === "low") return sp > 0 && sp < 60;
    if (activeFilter === "void") return !!wb.deadline_void_winner_id;
    return true;
  }

  function filteredCamps() { return CAMPS.filter(campMatches); }
  function currentCamp() {
    const list = filteredCamps();
    let c = list.find(x => x.campaign_id === activeCampID);
    if (!c && list.length) { c = list[0]; activeCampID = c.campaign_id; }
    return c || null;
  }

  function roleClass(role) {
    if (role === "kb_guided_breakthrough" || role === "spill_collapse" || role === "breakthrough") return "pill accent";
    if (role === "quick_win_void_cutoff" || role === "quick_score_flip") return "pill warn";
    if (role === "t0_or_compile_reject" || role === "check_fail") return "pill bad";
    return "pill";
  }

  function renderKPIs(list) {
    const totalSubs = list.reduce((a, c) => a + ((c.funnel_efficiency && c.funnel_efficiency.total_submissions) || 0), 0);
    const bt = list.reduce((a, c) => a + ((c.white_box.breakthrough_step_ids || []).length), 0);
    const sc = list.reduce((a, c) => a + ((c.white_box.spill_collapse_step_ids || []).length), 0);
    const voidLosses = list.filter(c => c.white_box.deadline_void_winner_id).length;
    const kbGains = list.reduce((a, c) => a + c.white_box.steps.filter(s => s.causal_role === "kb_guided_breakthrough").length, 0);
    const items = [
      ["Campaigns", list.length],
      ["Submissions", totalSubs],
      ["Breakthroughs", bt],
      ["Spill Collapses", sc],
      ["KB-Guided Gains", kbGains],
      ["Void Cutoffs", voidLosses],
    ];
    $("kpi-strip").innerHTML = items.map(([l, v]) => '<div class="kpi"><div class="label">' + esc(l) + '</div><div class="value">' + esc(v) + '</div></div>').join("");
  }

  function renderSelect(list) {
    const sel = $("camp-select");
    sel.innerHTML = list.map(c => {
      const sp = (c.white_box.confirmed_or_champ_speedup || 0).toFixed(2) + "x";
      const tag = c.white_box.deadline_void_winner_id ? " [VOID]" : "";
      return '<option value="' + esc(c.campaign_id) + '"' + (c.campaign_id === activeCampID ? " selected" : "") + '>' + esc(c.campaign_id + " (" + sp + ")" + tag) + '</option>';
    }).join("");
  }

  function xForSpill(sp) {
    const padL = 62, padR = 24, W = 760;
    const v = sp == null ? 0 : Math.max(0, Math.min(4200, sp));
    const t = Math.log1p(v) / Math.log1p(4200);
    return padL + t * (W - padL - padR);
  }
  function yForSpeed(s, maxS) {
    const padT = 22, padB = 46, H = 400;
    const v = Math.max(0, Math.min(maxS, s));
    return H - padB - (v / maxS) * (H - padT - padB);
  }

  function renderPhaseMap(list, cur) {
    const svg = $("phase-svg");
    const padL = 62, padR = 24, padT = 22, padB = 46, W = 760, H = 400;
    let maxS = 140;
    for (const c of list) {
      for (const st of c.white_box.steps) {
        if (st.speedup_vs_root > maxS) maxS = Math.ceil(st.speedup_vs_root / 20) * 20;
      }
    }
    const out = [];
    // Regime guide bands
    const spillTicks = [0, 50, 200, 1000, 2000, 4000];
    for (const t of spillTicks) {
      const x = xForSpill(t);
      out.push('<line x1="' + x + '" y1="' + padT + '" x2="' + x + '" y2="' + (H - padB) + '" stroke="#e4e4e7" stroke-width="1"/>');
      out.push('<text x="' + x + '" y="' + (H - padB + 18) + '" font-size="12" fill="#52525b" text-anchor="middle">' + t + '</text>');
    }
    for (let s = 0; s <= maxS; s += (maxS <= 160 ? 20 : 40)) {
      const y = yForSpeed(s, maxS);
      out.push('<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" stroke="#e4e4e7" stroke-width="1"/>');
      out.push('<text x="' + (padL - 8) + '" y="' + (y + 4) + '" font-size="12" fill="#52525b" text-anchor="end">' + s + 'x</text>');
    }
    out.push('<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#71717a" stroke-width="1.2"/>');
    out.push('<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#71717a" stroke-width="1.2"/>');
    out.push('<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 8) + '" font-size="12" fill="#52525b" text-anchor="middle">n_spills (log1p scale)</text>');
    out.push('<text x="16" y="' + ((padT + H - padB) / 2) + '" font-size="12" fill="#52525b" text-anchor="middle" transform="rotate(-90 16 ' + ((padT + H - padB) / 2) + ')">Speedup vs baseline</text>');

    // Active campaign trajectory path
    if (cur) {
      const pts = cur.white_box.steps.filter(s => s.purpose !== "confirm" && s.speedup_vs_root > 0 && s.n_spills != null);
      if (pts.length >= 2) {
        const d = pts.map((p, idx) => (idx ? "L" : "M") + xForSpill(p.n_spills).toFixed(1) + "," + yForSpeed(p.speedup_vs_root, maxS).toFixed(1)).join(" ");
        out.push('<path d="' + d + '" fill="none" stroke="#0f766e" stroke-width="2" stroke-opacity="0.6"/>');
      }
    }

    // All points across filtered campaigns
    for (const c of list) {
      const isCur = cur && c.campaign_id === cur.campaign_id;
      for (const st of c.white_box.steps) {
        if (st.purpose === "confirm" || !(st.speedup_vs_root > 0) || st.n_spills == null) continue;
        const x = xForSpill(st.n_spills);
        const y = yForSpeed(st.speedup_vs_root, maxS);
        const key = c.campaign_id + "::" + st.id;
        const isSel = key === selectedStepKey;
        const topo = (st.structure && st.structure.parallel_topology) || "";
        const fill = topo === "split_kv_2stage" ? "#0f766e" : "#52525b";
        const op = isSel ? 1 : (isCur ? 0.92 : 0.30);
        const sz = isSel ? 7.5 : (isCur ? 5.8 : 4.2);
        const stroke = isSel ? "#18181b" : "#ffffff";
        const sw = isSel ? 2.2 : 1;
        const tip = esc(c.campaign_id + " s" + String(st.seq).padStart(2, "0") + " " + st.speedup_vs_root.toFixed(2) + "x spills=" + st.n_spills + " " + topo + " [" + st.causal_role + "]");
        if (topo === "two_pass_materialized") {
          const pts = x + "," + (y - sz - 1) + " " + (x - sz - 1) + "," + (y + sz) + " " + (x + sz + 1) + "," + (y + sz);
          out.push('<polygon data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" points="' + pts + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></polygon>');
        } else if (topo === "single_cta_fused" || topo === "persistent_grid") {
          out.push('<rect data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" x="' + (x - sz) + '" y="' + (y - sz) + '" width="' + (sz * 2) + '" height="' + (sz * 2) + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></rect>');
        } else {
          out.push('<circle data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" cx="' + x + '" cy="' + y + '" r="' + sz + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></circle>');
        }
      }
    }
    svg.innerHTML = out.join("");
    svg.querySelectorAll("[data-step]").forEach(el => {
      el.addEventListener("click", () => {
        activeCampID = el.getAttribute("data-camp");
        selectedStepKey = activeCampID + "::" + el.getAttribute("data-step");
        render();
      });
    });
  }

  function renderInspector(cur) {
    const body = $("inspector-body");
    if (!cur) { $("inspector-seq").textContent = ""; body.innerHTML = '<div class="muted">No matching campaigns.</div>'; return; }
    let st = cur.white_box.steps.find(s => (cur.campaign_id + "::" + s.id) === selectedStepKey);
    if (!st) {
      st = cur.white_box.steps.find(s => s.causal_role === "quick_win_void_cutoff") ||
           cur.white_box.steps.find(s => s.causal_role === "kb_guided_breakthrough") ||
           cur.white_box.steps.find(s => s.causal_role === "spill_collapse") ||
           cur.white_box.steps[cur.white_box.steps.length - 1];
      if (st) selectedStepKey = cur.campaign_id + "::" + st.id;
    }
    if (!st) { body.innerHTML = '<div class="muted">No steps.</div>'; return; }
    $("inspector-title").textContent = cur.campaign_id;
    $("inspector-seq").textContent = "s" + String(st.seq).padStart(2, "0") + " · " + st.purpose + "/" + st.verdict;
    const refs = (st.injected_refs || []).map(r => '<span class="pill accent">' + esc(r) + '</span>').join("") || '<span class="muted">None</span>';
    const deltas = (st.structural_delta || []).map(d => '<span class="pill">' + esc(d) + '</span>').join("") || '<span class="muted">No structural diff</span>';
    const rs = (st.n_regs != null || st.n_spills != null) ? (String(st.n_regs == null ? "?" : st.n_regs) + " regs / " + String(st.n_spills == null ? "?" : st.n_spills) + " spills" + (st.delta_spills ? " (" + (st.delta_spills > 0 ? "+" : "") + st.delta_spills + ")" : "")) : "-";
    const diffHTML = st.diff_excerpt
      ? '<pre class="diff">' + st.diff_excerpt.split("\n").map(line => {
          if (line.startsWith("+ ")) return '<div class="add">' + esc(line) + '</div>';
          if (line.startsWith("- ")) return '<div class="rem">' + esc(line) + '</div>';
          return '<div>' + esc(line) + '</div>';
        }).join("") + '</pre>'
      : '<div class="muted">No changed structural lines vs parent.</div>';

    let caseHTML = "";
    const cEntries = Object.entries(st.case_speedups || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
    if (cEntries.length) {
      const mx = Math.max(...cEntries.map(e => e[1]), 1);
      caseHTML = '<div><div class="k muted" style="font-size:12px;margin-bottom:4px">Per-case speedup vs baseline</div><div class="case-bars">' +
        cEntries.map(([k, v]) => '<div class="case-bar-row"><span class="mono">case ' + esc(k) + '</span><div class="bar-track"><div class="bar-fill" style="width:' + Math.min(100, (v / mx) * 100).toFixed(1) + '%"></div></div><span class="mono" style="text-align:right">' + v.toFixed(1) + 'x</span></div>').join("") +
        '</div></div>';
    }
    body.innerHTML =
      '<div class="kv-row"><div class="k">Causal Role</div><div><span class="' + roleClass(st.causal_role) + '">' + esc(st.causal_role) + '</span> <span class="pill">' + esc(st.physical_regime || "-") + '</span></div></div>' +
      '<div class="kv-row"><div class="k">Speedup</div><div class="mono">' + (st.speedup_vs_root ? st.speedup_vs_root.toFixed(2) + "x" : "-") + (st.delta_vs_parent_pct ? " (" + (st.delta_vs_parent_pct > 0 ? "+" : "") + st.delta_vs_parent_pct.toFixed(1) + "% vs parent)" : "") + '</div></div>' +
      '<div class="kv-row"><div class="k">Resources</div><div class="mono">' + esc(rs) + (st.gpu_seconds ? " · " + st.gpu_seconds.toFixed(1) + "s GPU" : "") + '</div></div>' +
      '<div class="kv-row"><div class="k">Hypothesis</div><div>' + esc(st.hypothesis || "(none)") + '</div></div>' +
      '<div class="kv-row"><div class="k">Injected Refs</div><div>' + refs + '</div></div>' +
      '<div class="kv-row"><div class="k">Code Delta</div><div>' + deltas + '</div></div>' +
      diffHTML + caseHTML;
  }

  function renderDAG(cur) {
    const tbody = $("dag-tbody");
    if (!cur) { $("dag-meta").textContent = ""; tbody.innerHTML = ""; return; }
    const wb = cur.white_box;
    $("dag-meta").textContent = (wb.dominant_regime || "unknown") + " · champ " + (wb.confirmed_or_champ_speedup || 0).toFixed(2) + "x · peak quick " + (wb.peak_quick_speedup || 0).toFixed(2) + "x";
    tbody.innerHTML = wb.steps.map(st => {
      const key = cur.campaign_id + "::" + st.id;
      const par = (st.parent_id && st.parent_id !== "root" && st.parent_id.startsWith(cur.campaign_id + "-")) ? st.parent_id.slice(cur.campaign_id.length + 1) : (st.parent_id || "-");
      const rs = (st.n_regs != null || st.n_spills != null) ? (String(st.n_regs == null ? "?" : st.n_regs) + "/" + String(st.n_spills == null ? "?" : st.n_spills) + (st.delta_spills ? " (" + (st.delta_spills > 0 ? "+" : "") + st.delta_spills + ")" : "")) : "-";
      const topo = (st.structure && st.structure.parallel_topology) || "-";
      const dTxt = (st.structural_delta || []).slice(0, 3).join(", ");
      const refs = (st.injected_refs || []).map(r => r.replace("karsi::", "")).slice(0, 2).join(", ") + ((st.injected_refs || []).length > 2 ? " +" + ((st.injected_refs || []).length - 2) : "");
      return '<tr class="step-row' + (key === selectedStepKey ? " selected" : "") + '" data-step-key="' + esc(key) + '">' +
        '<td class="mono">s' + String(st.seq).padStart(2, "0") + '</td>' +
        '<td class="mono muted">' + esc(par) + '</td>' +
        '<td class="mono">' + esc(st.purpose + "/" + st.verdict) + '</td>' +
        '<td class="num mono">' + (st.speedup_vs_root ? st.speedup_vs_root.toFixed(2) + "x" : "-") + '</td>' +
        '<td class="num mono">' + (st.delta_vs_parent_pct ? (st.delta_vs_parent_pct > 0 ? "+" : "") + st.delta_vs_parent_pct.toFixed(1) + "%" : "-") + '</td>' +
        '<td class="num mono">' + esc(rs) + '</td>' +
        '<td class="mono">' + esc(topo + (dTxt ? " · " + dTxt : "")) + '</td>' +
        '<td class="mono muted">' + esc(refs || "-") + '</td>' +
        '<td><span class="' + roleClass(st.causal_role) + '">' + esc(st.causal_role) + '</span></td>' +
        '</tr>';
    }).join("");
    tbody.querySelectorAll("tr.step-row").forEach(tr => {
      tr.addEventListener("click", () => {
        selectedStepKey = tr.getAttribute("data-step-key");
        render();
      });
    });
  }

  function renderAttribution(list) {
    const map = new Map();
    for (const c of list) {
      for (const st of c.white_box.steps) {
        if (st.purpose === "confirm" || !(st.injected_refs || []).length) continue;
        const seen = new Set();
        for (const r of st.injected_refs) {
          if (seen.has(r)) continue;
          seen.add(r);
          let a = map.get(r);
          if (!a) {
            const kind = r.startsWith("kb_idx:") ? "kb_index" : r.startsWith("kb:") ? "kb_card" : r.startsWith("kb_hit:") ? "kb_hit" : (r.startsWith("pb-") || r.startsWith("pb:")) ? "playbook" : r.startsWith("hw_get:") ? "hw_profile" : "hint_or_rubric";
            a = { ref: r, kind, exp: 0, gain: 0, drop: 0, reg: 0, best: 0 };
            map.set(r, a);
          }
          a.exp++;
          if (st.causal_role === "t0_or_compile_reject" || st.causal_role === "check_fail" || st.causal_role === "slower_probe" || st.causal_role === "quick_score_flip") {
            a.reg++;
          } else if (st.verdict === "GAIN" || st.verdict === "PASS_FASTER") {
            a.gain++;
          } else if (st.verdict === "PASS_SLOWER_THAN_PARENT" || st.verdict === "REGRESSION_VS_PARENT" || st.verdict === "REGRESSION" || st.verdict.startsWith("FAIL_") || st.verdict.startsWith("INCORRECT") || st.verdict === "COMPILE_ERROR" || st.verdict === "SANITIZER_ERROR" || st.verdict === "REJECTED_T0") {
            a.reg++;
          }
          if (st.delta_spills != null && st.delta_spills <= -256) a.drop++;
          if ((st.delta_vs_parent_pct || 0) > a.best) a.best = st.delta_vs_parent_pct;
        }
      }
    }
    const rows = Array.from(map.values()).sort((a, b) => (b.drop - a.drop) || (b.exp - a.exp) || a.ref.localeCompare(b.ref));
    $("attr-scope").textContent = list.length + " campaign(s) · " + rows.length + " unique ref(s)";
    $("attr-tbody").innerHTML = rows.map(a =>
      '<tr><td class="mono">' + esc(a.ref) + '</td><td class="mono muted">' + esc(a.kind) + '</td>' +
      '<td class="num mono">' + a.exp + '</td><td class="num mono">' + a.gain + '</td>' +
      '<td class="num mono">' + a.drop + '</td><td class="num mono">' + a.reg + '</td>' +
      '<td class="num mono">' + (a.best >= 0 ? "+" : "") + a.best.toFixed(1) + '%</td></tr>'
    ).join("") || '<tr><td colspan="7" class="muted">No injected refs recorded.</td></tr>';
  }

  function render() {
    const list = filteredCamps();
    const cur = currentCamp();
    renderKPIs(list);
    renderSelect(list);
    renderPhaseMap(list, cur);
    renderInspector(cur);
    renderDAG(cur);
    renderAttribution(list);
  }

  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.getAttribute("data-filter");
      selectedStepKey = "";
      render();
    });
  });
  $("camp-select").addEventListener("change", e => {
    activeCampID = e.target.value;
    selectedStepKey = "";
    render();
  });
  render();
})();
</script>
</body>
</html>
`
}
