import { maskSummary } from "../MaskControls";
import { useEffect, useRef, useState } from "react";
import { api, type Json } from "../api";
import { Card, Empty, ErrorBox, PALETTE } from "../ui";

const SRC_COLOR = ["transparent", "#a855f7", "#0ea5e9", "#10b981"]; // none, verify, template, detector

function Timeline({ d, t, setT }: { d: Json; t: number; setT: (x: number) => void }) {
  const tl = d.timeline, nb = tl.detections.length, bf = d.bin_frames, fps = d.fps || 25;
  const tracks = (d.track_spans ?? []).slice(0, 12);
  const sites = Object.entries(tl.site_scores ?? {}) as [string, (number | null)[]][];
  const W = 1000, L = 90, X = (b: number) => L + (b / nb) * (W - L - 10);
  const rowsY = { det: 4, src: 50, score: 66, mask: 114, tr: 132 };
  const H = rowsY.tr + tracks.length * 9 + 22;
  const svg = useRef<SVGSVGElement>(null);
  const frameToX = (f: number) => X(f / bf);
  const click = (e: React.MouseEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const xv = ((e.clientX - r.left) / r.width) * W;
    const b = Math.max(0, Math.min(nb, ((xv - L) / (W - L - 10)) * nb));
    setT(Number(((b * bf) / fps).toFixed(2)));
  };
  const dur = d.n_frames / fps;
  return (
    <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className="w-full cursor-crosshair select-none" onClick={click} data-testid="diag-timeline">
      {[["detections", rowsY.det + 20], ["track source", rowsY.src + 8], ["verify score", rowsY.score + 24], ["mask", rowsY.mask + 8]].map(([l, y]) =>
        <text key={l as string} x={4} y={y as number} fontSize="10" fill="#64748b">{l}</text>)}
      {tl.max_conf.map((c: number, b: number) => c > 0 && <rect key={b} x={X(b)} y={rowsY.det + 40 * (1 - c)} width={Math.max(1, X(1) - X(0))} height={40 * c} fill="#f59e0b"><title>{`${tl.detections[b]} detections, max conf ${c}`}</title></rect>)}
      {tl.target_source.map((s: number, b: number) => s > 0 && <rect key={b} x={X(b)} y={rowsY.src} width={Math.max(1, X(1) - X(0))} height={10} fill={SRC_COLOR[s]} />)}
      <rect x={L} y={rowsY.score} width={W - L - 10} height={40} fill="none" stroke="#e2e8f0" />
      {sites.map(([sid, pts], k) => (
        <polyline key={sid} fill="none" stroke={PALETTE[k % PALETTE.length]} strokeWidth="1.2"
          points={pts.map((v, b) => (v == null ? null : `${X(b)},${rowsY.score + 40 * (1 - Math.max(0, Math.min(1, v)))}`)).filter(Boolean).join(" ")} />))}
      {tl.mask_fraction.map((m: number, b: number) => m > 0 && <rect key={b} x={X(b)} y={rowsY.mask} width={Math.max(1, X(1) - X(0))} height={10} fill="#ef4444" opacity={0.25 + 0.75 * m} />)}
      {tracks.map((tr: Json, k: number) => (
        <g key={tr.track_id}>
          <text x={4} y={rowsY.tr + k * 9 + 7} fontSize="8" fill="#64748b">T{tr.track_id} s{tr.site_id ?? "-"} ({tr.hits})</text>
          <rect x={frameToX(tr.first_frame)} y={rowsY.tr + k * 9} width={Math.max(1, frameToX(tr.last_frame) - frameToX(tr.first_frame))} height={6} fill={tr.is_target ? "#10b981" : "#94a3b8"} />
        </g>))}
      {[0, 0.25, 0.5, 0.75, 1].map((f) => <text key={f} x={L + f * (W - L - 10)} y={H - 4} fontSize="9" fill="#94a3b8" textAnchor="middle">{(f * dur).toFixed(1)}s</text>)}
      <line x1={frameToX(t * fps)} x2={frameToX(t * fps)} y1={0} y2={H - 14} stroke="#111827" strokeWidth="1.5" data-testid="diag-cursor" />
    </svg>
  );
}

export default function Diagnostics({ id }: { id: number }) {
  const [d, setD] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  const [t, setT] = useState(0);
  const [tq, setTq] = useState(0);
  const [st, setSt] = useState<Json>(null);
  const [layers, setLayers] = useState(true);
  useEffect(() => {
    setD(null);
    api.get(`/api/exports/${id}/diagnostics`).then((x) => {
      setD(x); setErr(null);
      const fps = x.source?.fps_float ?? 25;
      const seg = x.segments?.[0];
      const t0 = seg ? Number((((seg[0] + seg[1]) / 2) / fps).toFixed(2)) : 0;
      setT(t0); setTq(t0);
    }).catch((e) => setErr(e.message));
  }, [id]);
  useEffect(() => { const h = window.setTimeout(() => setTq(t), 250); return () => window.clearTimeout(h); }, [t]);
  useEffect(() => { if (d?.has_timeline) api.get(`/api/exports/${id}/frame-state?t=${tq}`).then(setSt).catch(() => setSt(null)); }, [id, tq, d]);
  if (err) return <ErrorBox error={err} />;
  if (!d) return null;
  const fps = d.source?.fps_float ?? 25, dur = d.source?.duration ?? 0;
  const ex = d.explain;
  const totalT = d.timings.reduce((a: number, x: Json) => a + (x.seconds || 0), 0) || 1;
  return (
    <Card title="Processing diagnostics" className="mt-4" testid="diagnostics"
      actions={<>
        <a data-testid="diag-report" href={`/api/exports/${id}/report.json`} target="_blank" rel="noreferrer" className="text-xs text-indigo-600 underline">report.json</a>
        {d.has_timeline && <a data-testid="diag-file" href={`/api/exports/${id}/diagnostics.json`} target="_blank" rel="noreferrer" className="text-xs text-indigo-600 underline">diagnostics.json</a>}
      </>}>
      <div className="rounded-md bg-slate-50 p-3 text-sm" data-testid="diag-why"><span className="font-semibold">Why this target: </span>{ex.why}</div>
      <div className="mt-2 text-xs text-slate-600" data-testid="diag-mask"><span className="font-semibold">Mask: </span>{maskSummary(d.mask)}{d.mask?.legacy ? " (processed before mask styles existed)" : ""}</div>
      <div className="mt-3 overflow-auto">
        <table data-testid="diag-sites">
          <thead><tr><th>Site</th><th>Box</th><th>Hits</th><th>Span</th><th>Evidence</th><th>Gates</th><th>Static</th><th>Prior</th><th>Coverage</th><th>Template q.</th><th>Final score</th><th /></tr></thead>
          <tbody>{ex.sites.length ? ex.sites.map((s: Json) => (
            <tr key={s.site_id} className={s.is_target ? "bg-emerald-50" : ""}>
              <td className="text-xs">{s.site_id} <span className="text-slate-400">T{(s.track_ids ?? []).join(",")}</span></td>
              <td className="font-mono text-[10px]">{(s.box ?? []).map((v: number) => Math.round(v)).join(",")}</td>
              <td className="text-xs">{s.hits}</td><td className="text-xs">{s.span_s}s</td><td className="text-xs">{s.evidence}</td>
              <td className="text-xs">{s.checks.map((c: Json) => <span key={c.name} title={`${c.name} ${c.value} ${c.op} ${c.need}`} className={`mr-1 rounded px-1 ${c.ok ? "bg-emerald-100 text-emerald-700" : "bg-red-100 text-red-700"}`}>{c.ok ? "✓" : "✗"} {c.name.split(" ")[0]}</span>)}</td>
              <td className="text-xs">{s.static ? "yes" : "no"}</td><td className="text-xs">{s.prior}</td>
              <td className="text-xs">{s.coverage ?? "—"}</td><td className="text-xs">{s.template_quality ?? "—"}</td>
              <td className="text-xs font-semibold">{s.final_score}</td><td className="text-xs">{s.is_target ? "TARGET" : s.verified ? "verified" : ""}</td>
            </tr>)) : <tr><td colSpan={12}><Empty>No candidate sites.</Empty></td></tr>}</tbody>
        </table>
        <p className="mt-1 text-[11px] text-slate-400">Gates: hits ≥ {ex.thresholds.min_hits}, span ≥ {ex.thresholds.min_duration_s}s, evidence ≥ {ex.thresholds.min_target_score}. Final score = evidence × prior × (1 + {ex.thresholds.verify_coverage_weight} × presence coverage).</p>
      </div>
      <div className="mt-3" data-testid="diag-timings">
        <div className="mb-1 text-xs font-semibold text-slate-600">Stage timings ({d.timing?.total_s}s total, {d.timing?.speed_vs_realtime}× realtime, GPU peak {d.timing?.gpu_peak_allocated_mb ?? "—"} MB)</div>
        <div className="flex h-5 overflow-hidden rounded">
          {d.timings.map((x: Json, k: number) => <div key={x.stage} style={{ width: `${(100 * (x.seconds || 0)) / totalT}%`, background: PALETTE[k % PALETTE.length] }} title={`${x.stage}: ${x.seconds}s`} />)}
        </div>
        <div className="mt-1 flex flex-wrap gap-3 text-xs text-slate-500">{d.timings.map((x: Json, k: number) => <span key={x.stage}><span className="mr-1 inline-block h-2 w-3 rounded" style={{ background: PALETTE[k % PALETTE.length] }} />{x.stage} {x.seconds}s</span>)}</div>
      </div>
      {d.has_timeline ? (
        <div className="mt-4">
          <div className="mb-1 text-xs font-semibold text-slate-600">Timeline (click to jump) · {d.n_frames} frames, {d.bin_frames} frame(s) per bin, detector every {d.stride} frame(s)</div>
          <Timeline d={d} t={t} setT={setT} />
          <div className="flex flex-wrap gap-3 text-[11px] text-slate-500">
            <span><span className="mr-1 inline-block h-2 w-3" style={{ background: "#f59e0b" }} />detector max conf</span>
            {["verify", "template", "detector"].map((n, k) => <span key={n}><span className="mr-1 inline-block h-2 w-3" style={{ background: SRC_COLOR[k + 1] }} />target seen by {n}</span>)}
            {Object.keys(d.timeline.site_scores ?? {}).map((sid, k) => <span key={sid}><span className="mr-1 inline-block h-2 w-3" style={{ background: PALETTE[k % PALETTE.length] }} />site {sid} presence score</span>)}
            <span><span className="mr-1 inline-block h-2 w-3" style={{ background: "#ef4444" }} />mask on</span>
            <span><span className="mr-1 inline-block h-2 w-3" style={{ background: "#10b981" }} />target track</span>
          </div>
          <div className="mt-3 flex items-center gap-3 text-sm">
            <span className="text-xs text-slate-500">Frame</span>
            <input type="range" data-testid="diag-scrub" min={0} max={Math.max(0, dur - 0.05)} step={1 / fps} value={t} onChange={(e) => setT(Number(e.target.value))} className="flex-1 border-0 p-0" />
            <span className="w-32 font-mono text-xs">{t.toFixed(2)} s · f{Math.round(t * fps)}</span>
            <label className="flex items-center gap-1 text-xs"><input type="checkbox" className="w-auto" checked={layers} onChange={() => setLayers(!layers)} data-testid="diag-layers" />overlay</label>
          </div>
          {st && <div className="mt-1 text-xs text-slate-600" data-testid="diag-state">frame {st.frame}: {st.detections.length} detection(s) at sampled frame {st.det_frame ?? "—"} · {st.tracks.length} track(s){st.tracks.length ? ` (${st.tracks.map((x: Json) => `T${x.track_id} ${x.source}${x.is_target ? " target" : ""}`).join(", ")})` : ""} · mask {st.mask ? `ON [${st.mask.join(",")}]` : "off"}</div>}
          <img data-testid="diag-frame" src={`/api/exports/${id}/frame?t=${tq}&layers=${layers ? 1 : 0}`} className="mt-2 w-full max-w-4xl rounded-md border border-slate-200 bg-slate-100" alt="frame with overlay" />
          <p className="mt-1 text-[11px] text-slate-400">Overlay: orange = raw detections (nearest sampled frame), green = target track, blue = other tracks, red = mask box written to the output, dashed grey = candidate sites.</p>
        </div>
      ) : <Empty>{d.note}</Empty>}
    </Card>
  );
}
