// Line charts with uPlot. Lines of one chart share the time axis and one unit.
import uPlot from "uplot";

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const axis = () => ({ stroke: css("--quiet"), grid: { stroke: "#2a2a2a", width: 1 }, ticks: { show: false }, font: "11px system-ui" });
const number = digits => (_, v) => v == null ? "–" : v.toFixed(digits);

/** Puts lines with their own times on one common time axis. */
function join(lines) {
  return uPlot.join(lines.map(l => [l.t, l.y]), lines.map(() => [1]));
}

/** One small chart per joint; lines: [{label, color, t, y}], limits: [low, high]. */
export function jointChart(parent, title, lines, limits, sync) {
  const low = Math.min(...lines.flatMap(l => l.y)), high = Math.max(...lines.flatMap(l => l.y));
  const span = Math.max(high - low, 1e-3);
  // A limit is drawn when the motion comes near it; otherwise it would flatten the line.
  const near = limits.filter(l => l > low - span && l < high + span);
  const range = [Math.min(low, ...near) - 0.08 * span, Math.max(high, ...near) + 0.08 * span];
  return new uPlot({
    title, width: parent.clientWidth, height: 130,
    cursor: { sync: { key: sync }, points: { size: 8 } },
    scales: { x: { time: false }, y: { range } },
    axes: [{ ...axis(), size: 26 }, { ...axis(), size: 46 }],
    series: [{ label: "s", value: number(2) }, ...lines.map(l => ({
      label: l.label, stroke: l.color, width: 2, points: { show: false }, spanGaps: true, value: number(3) }))],
    hooks: { draw: [u => {
      const { ctx, bbox } = u;
      ctx.save();
      ctx.strokeStyle = css("--quiet");
      ctx.setLineDash([6, 5]);
      for (const limit of near) {
        const y = u.valToPos(limit, "y", true);
        ctx.beginPath(); ctx.moveTo(bbox.left, y); ctx.lineTo(bbox.left + bbox.width, y); ctx.stroke();
      }
      if (u.playhead != null) {
        const x = u.valToPos(u.playhead, "x", true);
        ctx.setLineDash([]); ctx.strokeStyle = css("--text");
        ctx.beginPath(); ctx.moveTo(x, bbox.top); ctx.lineTo(x, bbox.top + bbox.height); ctx.stroke();
      }
      ctx.restore();
    }] },
  }, join(lines), parent);
}

/** How the episodes of a training ended, in percent over minutes. */
export function learningCurve(parent, rows) {
  const line = (label, color) => ({ label, stroke: css(color), width: 2, points: { show: false }, value: (_, v) => v == null ? "–" : `${v.toFixed(0)} %` });
  return new uPlot({
    width: parent.clientWidth, height: 230,
    scales: { x: { time: false }, y: { range: [0, 100] } },
    axes: [{ ...axis(), label: "minutes", labelSize: 20 }, { ...axis(), size: 50, values: (_, v) => v.map(x => `${x} %`) }],
    series: [{ label: "min", value: number(1) }, line("reached", "--series-1"), line("collision", "--series-2"), line("timeout", "--series-3")],
  }, curveData(rows), parent);
}

export const curveData = rows => [rows.map(r => r.seconds / 60), ...["reached", "collision", "timeout"].map(k => rows.map(r => 100 * r[k]))];
