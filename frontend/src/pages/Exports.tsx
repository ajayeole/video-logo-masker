import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, base, fmtDur, fmtTime, type Export, type Json } from "../api";
import { useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, PageHeader } from "../ui";
import Diagnostics from "./Diagnostics";
import { maskSummary } from "../MaskControls";

function Props({ title, v }: { title: string; v: Json }) {
  if (!v) return null;
  return (
    <div className="rounded-md bg-slate-50 p-3 text-xs">
      <div className="mb-1 font-semibold text-slate-600">{title}</div>
      <div>{v.width}×{v.height} · {v.fps_float?.toFixed?.(3)} fps · {v.frames} frames · {v.duration?.toFixed?.(2)} s</div>
      <div>{v.codec} {v.pix_fmt} · {v.container}</div>
      <div>audio: {v.audio?.length ? v.audio.map((a: Json) => `${a.codec} ${a.channels}ch ${a.sample_rate} Hz (${a.duration?.toFixed?.(2)} s)`).join(", ") : "none"}</div>
    </div>
  );
}

function Detail({ id }: { id: number }) {
  const [e, setE] = useState<Export | null>(null);
  const [t, setT] = useState<number | null>(null);
  const [open, setOpen] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.get<Export>(`/api/exports/${id}`).then((x) => { setE(x); setT(Number((x.default_time ?? 0).toFixed(2))); setOpen(null); }).catch((er) => setErr(er.message)); }, [id]);
  if (!e) return <ErrorBox error={err} />;
  const r = e.report_data ?? {};
  const dur = r.source?.duration ?? 0;
  const fps = r.source?.fps_float ?? 25;
  const q = `t=${t ?? 0}`;
  return (
    <Card testid="export-detail" title={<span>{base(e.input)} → {base(e.output)} <Badge status={e.status} /></span>}
      actions={<>
        <Button data-testid="open-folder" disabled={!e.output} onClick={() => api.post(`/api/exports/${id}/open`).then(setOpen).catch((er) => setErr(er.message))}>Open output location</Button>
        {e.output_exists && <a href={`/api/exports/${id}/file`}><Button>Download</Button></a>}
      </>}>
      <ErrorBox error={err} />
      {open && <div className="mb-3 rounded-md bg-slate-50 px-3 py-2 text-xs" data-testid="open-result">{open.opened ? "Opened in the file manager: " : "Folder: "}<span className="font-mono">{open.path}</span>{open.note ? ` (${open.note})` : ""}</div>}
      <div className="mb-3 flex items-center gap-3 text-sm">
        <span className="text-xs text-slate-500">Frame at</span>
        <input type="range" min={0} max={Math.max(0, dur - 0.05)} step={0.05} value={t ?? 0} onChange={(ev) => setT(Number(ev.target.value))} className="flex-1 border-0 p-0" />
        <span className="w-28 font-mono text-xs">{(t ?? 0).toFixed(2)} s · f{Math.round((t ?? 0) * fps)}</span>
        {(r.segments ?? []).map((s: number[], i: number) => <Button key={i} kind="ghost" className="!px-1.5 !py-0 text-xs" onClick={() => setT(Number((((s[0] + s[1]) / 2) / fps).toFixed(2)))}>mask {i + 1}: {(s[0] / fps).toFixed(1)}–{(s[1] / fps).toFixed(1)} s</Button>)}
      </div>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3" data-testid="previews">
        {([["regions", "Detected regions (input)"], ["before", "Before"], ["after", "After (masked output)"]] as const).map(([w, l]) => (
          <figure key={w}>
            <figcaption className="mb-1 text-xs font-medium text-slate-600">{l}</figcaption>
            {w === "after" && !e.output_exists ? <Empty>output not available</Empty> :
              <img data-testid={`preview-${w}`} src={`/api/exports/${id}/preview?which=${w}&${q}`} className="w-full rounded-md border border-slate-200 bg-slate-100" alt={l} />}
          </figure>
        ))}
      </div>
      <p className="mt-1 text-xs text-slate-400">Green = selected target logo site; orange = other candidate sites (not masked).</p>
      <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
        <Props title="Source" v={r.source} />
        <Props title="Output" v={r.validation?.output} />
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 text-xs md:grid-cols-4">
        <div className="rounded-md bg-slate-50 p-3"><div className="mb-1 font-semibold text-slate-600">Target</div>
          {r.target ? <>masked {r.target.masked_frames} frames ({(r.target.masked_fraction * 100).toFixed(1)}%) · {r.target.detector_hits} detector hits · {r.target.merged_reappearances} reappearances merged · score {r.target.score}</> : r.output_note ?? "no target"}</div>
        <div className="rounded-md bg-slate-50 p-3" data-testid="export-mask"><div className="mb-1 font-semibold text-slate-600">Mask</div>
          {maskSummary(r.config?.mask ?? (r.config?.mask_color_rgb ? { type: "solid", color_rgb: r.config.mask_color_rgb } : null))}
          {r.encode?.mask_filter && <div className="text-slate-500">renderer {r.encode.render_mode} · {r.encode.mask_filter}</div>}</div>
        <div className="rounded-md bg-slate-50 p-3"><div className="mb-1 font-semibold text-slate-600">Encoding</div>
          {r.encode ? <>video {r.encode.video_codec} {r.encode.pix_fmt} · audio {r.encode.audio?.join(", ") || "none"}{r.encode.conversions?.length ? <div className="text-amber-700">conversions: {r.encode.conversions.join("; ")}</div> : null}</> : "—"}</div>
        <div className="rounded-md bg-slate-50 p-3"><div className="mb-1 font-semibold text-slate-600">Validation</div>
          {r.validation?.ok != null ? <><Badge status={r.validation.ok ? "done" : "error"} label={r.validation.ok ? "output valid" : "failed"} /> {(r.validation.errors ?? []).concat(r.validation.warnings ?? []).join("; ")}</> : "—"}</div>
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
        <div className="rounded-md bg-slate-50 p-3"><div className="mb-1 font-semibold text-slate-600">Run</div>
          model {e.model} (sha {e.model_sha?.slice(0, 12)}) · {fmtDur(e.elapsed_s)} · {e.speed ? `${e.speed}× realtime` : ""} · {fmtTime(e.created)} · job #{e.job_id}
          {r.timing && <div className="text-slate-500">analyze {r.timing.analyze_s}s · render {r.timing.render_s}s · GPU peak {r.timing.gpu_peak_allocated_mb ?? "—"} MB</div>}</div>
        <div className="rounded-md bg-slate-50 p-3"><div className="mb-1 font-semibold text-slate-600">Configuration overrides</div>
          <pre className="whitespace-pre-wrap font-mono text-[11px]">{JSON.stringify(e.config, null, 1)}</pre></div>
      </div>
      {e.error && <ErrorBox error={e.error} />}
    </Card>
  );
}

export default function Exports() {
  const [rows, setRows] = useState<Export[]>([]);
  const [status, setStatus] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [params, setParams] = useSearchParams();
  const { version } = useLive();
  const sel = params.get("id") ? Number(params.get("id")) : null;
  useEffect(() => { api.get<Export[]>(`/api/exports${status ? `?status=${status}` : ""}`).then((r) => { setRows(r); setErr(null); }).catch((e) => setErr(e.message)); }, [status, version]);
  return (
    <div data-testid="page-exports">
      <PageHeader title="Export & History" sub="Every processed video with its status, timing, model version and configuration." />
      <ErrorBox error={err} />
      <Card actions={<select value={status} onChange={(e) => setStatus(e.target.value)}><option value="">all statuses</option>{["masked", "no_logo_verified", "skipped_exists", "failed_validation", "error", "cancelled"].map((s) => <option key={s}>{s}</option>)}</select>} title={`${rows.length} exports`}>
        {rows.length ? (
          <div className="max-h-96 overflow-auto">
            <table data-testid="exports-table">
              <thead><tr><th>Time</th><th>Input</th><th>Status</th><th>Output</th><th>Model</th><th>Took</th><th>Speed</th></tr></thead>
              <tbody>{rows.map((r) => (
                <tr key={r.id} data-testid="export-row" className={`cursor-pointer hover:bg-slate-50 ${sel === r.id ? "bg-indigo-50/60" : ""}`} onClick={() => setParams({ id: String(r.id) })}>
                  <td className="whitespace-nowrap text-xs text-slate-500">{fmtTime(r.created)}</td><td className="text-xs">{base(r.input)}</td><td><Badge status={r.status} /></td>
                  <td className="break-all text-xs">{r.output ?? <span className="text-red-600">{r.error}</span>}</td><td className="text-xs">{r.model}</td><td className="text-xs">{fmtDur(r.elapsed_s)}</td><td className="text-xs">{r.speed ? `${r.speed}×` : "—"}</td>
                </tr>))}</tbody>
            </table>
          </div>
        ) : <Empty>No processed videos yet.</Empty>}
      </Card>
      <div className="mt-4">{sel ? <><Detail id={sel} /><Diagnostics id={sel} /></> : rows.length ? <Empty>Select an export to preview it.</Empty> : null}</div>
    </div>
  );
}
