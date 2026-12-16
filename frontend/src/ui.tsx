import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, type Job, type Json } from "./api";

export function Card({ title, actions, children, className = "", testid }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; testid?: string }) {
  return (
    <section data-testid={testid} className={`rounded-xl border border-slate-200 bg-white shadow-sm ${className}`}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5">
          <h2 className="text-sm font-semibold text-slate-700">{title}</h2>
          <div className="flex items-center gap-2">{actions}</div>
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

type BtnKind = "primary" | "secondary" | "danger" | "ghost";
export function Button({ kind = "secondary", className = "", ...p }: React.ButtonHTMLAttributes<HTMLButtonElement> & { kind?: BtnKind }) {
  const k: Record<BtnKind, string> = {
    primary: "bg-indigo-600 text-white hover:bg-indigo-700 disabled:bg-indigo-300",
    secondary: "border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 disabled:text-slate-400",
    danger: "border border-red-200 bg-white text-red-600 hover:bg-red-50 disabled:text-red-300",
    ghost: "text-slate-600 hover:bg-slate-100",
  };
  return <button {...p} className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition disabled:cursor-not-allowed ${k[kind]} ${className}`} />;
}

const STATUS: Record<string, [string, string]> = {
  queued: ["Queued", "bg-slate-100 text-slate-600"],
  starting: ["Starting", "bg-sky-100 text-sky-700"],
  waiting_gpu: ["Waiting for GPU", "bg-amber-100 text-amber-800"],
  running: ["Running", "bg-blue-100 text-blue-700"],
  done: ["Done", "bg-emerald-100 text-emerald-700"],
  masked: ["Masked", "bg-emerald-100 text-emerald-700"],
  ready: ["Ready", "bg-emerald-100 text-emerald-700"],
  no_logo_verified: ["No logo (copied)", "bg-slate-100 text-slate-700"],
  skipped_exists: ["Skipped (exists)", "bg-slate-100 text-slate-600"],
  importing: ["Importing", "bg-blue-100 text-blue-700"],
  error: ["Error", "bg-red-100 text-red-700"],
  failed_validation: ["Failed validation", "bg-red-100 text-red-700"],
  cancelled: ["Cancelled", "bg-slate-200 text-slate-600"],
  interrupted: ["Interrupted", "bg-orange-100 text-orange-700"],
};
export function Badge({ status, label }: { status: string; label?: string }) {
  const [l, c] = STATUS[status] ?? [status, "bg-slate-100 text-slate-600"];
  return <span data-status={status} className={`inline-flex items-center whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-medium ${c}`}>{label ?? l}</span>;
}

export function Progress({ value, className = "" }: { value?: number | null; className?: string }) {
  const v = Math.max(0, Math.min(1, value ?? 0));
  return (
    <div className={`h-2 w-full overflow-hidden rounded-full bg-slate-100 ${className}`}>
      <div className="h-full rounded-full bg-indigo-500 transition-all" style={{ width: `${v * 100}%` }} />
    </div>
  );
}

export function Meter({ label, used, total, unit, warn = 0.85 }: { label: string; used?: number | null; total?: number | null; unit: string; warn?: number }) {
  const f = used != null && total ? used / total : 0;
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-slate-500"><span>{label}</span><span>{used != null && total ? `${Math.round(used).toLocaleString()} / ${Math.round(total).toLocaleString()} ${unit}` : "—"}</span></div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-100"><div className={`h-full rounded-full ${f > warn ? "bg-red-500" : "bg-emerald-500"}`} style={{ width: `${f * 100}%` }} /></div>
    </div>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div>
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-slate-800">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function Field({ label, hint, children, className = "" }: { label: string; hint?: string; children: ReactNode; className?: string }) {
  return (
    <label className={`flex flex-col gap-1 text-sm ${className}`}>
      <span className="font-medium text-slate-600">{label}</span>
      {children}
      {hint && <span className="text-xs text-slate-400">{hint}</span>}
    </label>
  );
}

export function ErrorBox({ error, onClose }: { error: string | null; onClose?: () => void }) {
  if (!error) return null;
  return (
    <div role="alert" data-testid="error" className="mb-3 flex items-start justify-between gap-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
      <span className="whitespace-pre-wrap">{error}</span>
      {onClose && <button className="text-red-400 hover:text-red-700" onClick={onClose}>✕</button>}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-md border border-dashed border-slate-200 p-6 text-center text-sm text-slate-400">{children}</div>;
}

export function Modal({ open, title, onClose, children, wide }: { open: boolean; title: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4" onMouseDown={onClose}>
      <div className={`max-h-[90vh] w-full overflow-auto rounded-xl bg-white shadow-xl ${wide ? "max-w-4xl" : "max-w-xl"}`} onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <h3 className="font-semibold">{title}</h3>
          <button className="text-slate-400 hover:text-slate-700" onClick={onClose}>✕</button>
        </div>
        <div className="p-4">{children}</div>
      </div>
    </div>
  );
}

export function Tabs<T extends string>({ value, onChange, tabs }: { value: T; onChange: (v: T) => void; tabs: [T, string][] }) {
  return (
    <div className="mb-3 flex gap-1 rounded-lg bg-slate-100 p-1 text-sm">
      {tabs.map(([v, l]) => (
        <button key={v} data-testid={`tab-${v}`} onClick={() => onChange(v)} className={`flex-1 rounded-md px-3 py-1.5 font-medium ${value === v ? "bg-white text-indigo-700 shadow-sm" : "text-slate-500 hover:text-slate-700"}`}>{l}</button>
      ))}
    </div>
  );
}

export interface Series { name: string; color: string; points: (number | null)[] }
export function LineChart({ series, height = 160, yMin, yMax, xLabel }: { series: Series[]; height?: number; yMin?: number; yMax?: number; xLabel?: string }) {
  const W = 520, H = height, P = { l: 40, r: 8, t: 8, b: 22 };
  const all = series.flatMap((s) => s.points.filter((p): p is number => p != null && Number.isFinite(p)));
  const n = Math.max(0, ...series.map((s) => s.points.length));
  if (!all.length || n < 1) return <Empty>No data yet</Empty>;
  let lo = yMin ?? Math.min(...all), hi = yMax ?? Math.max(...all);
  if (hi - lo < 1e-9) { hi = lo + 1; }
  const x = (i: number) => P.l + (n <= 1 ? 0 : (i / (n - 1)) * (W - P.l - P.r));
  const y = (v: number) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
  const ticks = [lo, (lo + hi) / 2, hi];
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img">
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} stroke="#e2e8f0" />
            <text x={P.l - 4} y={y(t) + 3} textAnchor="end" fontSize="9" fill="#94a3b8">{Math.abs(t) >= 100 ? t.toFixed(0) : t.toFixed(3)}</text>
          </g>
        ))}
        <text x={W - P.r} y={H - 4} textAnchor="end" fontSize="9" fill="#94a3b8">{xLabel ?? ""} {n}</text>
        <text x={P.l} y={H - 4} fontSize="9" fill="#94a3b8">1</text>
        {series.map((s) => {
          const pts = s.points.map((v, i) => (v == null || !Number.isFinite(v) ? null : `${x(i)},${y(v)}`)).filter(Boolean);
          return (
            <g key={s.name}>
              <polyline points={pts.join(" ")} fill="none" stroke={s.color} strokeWidth="1.8" />
              {n <= 40 && s.points.map((v, i) => v != null && Number.isFinite(v) ? <circle key={i} cx={x(i)} cy={y(v)} r="2" fill={s.color} /> : null)}
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex flex-wrap gap-3 text-xs text-slate-500">
        {series.map((s) => <span key={s.name} className="inline-flex items-center gap-1"><span className="inline-block h-2 w-3 rounded" style={{ background: s.color }} />{s.name}</span>)}
      </div>
    </div>
  );
}

export function JobLog({ job, lines = 200 }: { job: Job; lines?: number }) {
  const [log, setLog] = useState<string[]>([]);
  const [path, setPath] = useState<string | null>(null);
  const active = ["queued", "starting", "waiting_gpu", "running"].includes(job.status);
  const pre = useRef<HTMLPreElement>(null);
  useEffect(() => { if (pre.current) pre.current.scrollTop = pre.current.scrollHeight; }, [log]);
  useEffect(() => {
    let stop = false;
    const load = () => api.get<Json>(`/api/jobs/${job.id}/log?tail=${lines}`).then((r) => { if (!stop) { setLog(r.lines); setPath(r.path); } }).catch(() => {});
    load();
    const t = active ? window.setInterval(load, 3000) : undefined;
    return () => { stop = true; window.clearInterval(t); };
  }, [job.id, active, lines]);
  return (
    <div>
      <pre ref={pre} data-testid="job-log" className="max-h-72 overflow-auto rounded-md bg-slate-900 p-3 text-[11px] leading-4 text-slate-100">{log.length ? log.join("\n") : "(no log output yet)"}</pre>
      {path && <div className="mt-1 truncate text-xs text-slate-400">{path}</div>}
    </div>
  );
}

export function GpuWait({ job }: { job: Job }) {
  const w = job.progress?.gpu_wait;
  if (job.status !== "waiting_gpu" || !w) return null;
  return (
    <div data-testid="gpu-wait" className="mt-2 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800">
      {w.reason === "queue"
        ? `Waiting its turn in the GPU queue: job #${w.ahead?.id} (${w.ahead?.kind}) goes first by the scheduling policy/priority. See GPU Queue.`
        : w.reason === "vram"
        ? `Waiting for GPU memory: ${Math.round(w.free_mb)} MB free, ${Math.round(w.need_mb)} MB needed.`
        : `Waiting for GPU: in use by ${w.holder?.owner ?? "another worker"} (pid ${w.holder?.pid ?? "?"}${w.holder?.since ? `, since ${new Date(w.holder.since).toLocaleTimeString()}` : ""}). This job starts automatically when the GPU is free.`}
    </div>
  );
}

export function PageHeader({ title, sub, actions }: { title: string; sub?: string; actions?: ReactNode }) {
  return (
    <div className="mb-5 flex items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold text-slate-800">{title}</h1>
        {sub && <p className="mt-0.5 text-sm text-slate-500">{sub}</p>}
      </div>
      <div className="flex gap-2">{actions}</div>
    </div>
  );
}

export const PALETTE = ["#6366f1", "#ef4444", "#10b981", "#f59e0b", "#0ea5e9", "#a855f7", "#64748b", "#ec4899"];

/** Count grid rendered as coloured cells (row 0 = top of the image). */
export function Heatmap({ grid, label, cell = 12, xLabels, yLabels, testid }: { grid: number[][]; label?: string; cell?: number; xLabels?: [string, string]; yLabels?: [string, string]; testid?: string }) {
  const max = Math.max(1, ...grid.flat());
  const rows = grid.length, cols = grid[0]?.length ?? 0;
  return (
    <div data-testid={testid}>
      {label && <div className="mb-1 text-xs font-semibold text-slate-600">{label}</div>}
      <div className="flex gap-1">
        {yLabels && <div className="flex flex-col justify-between text-[9px] text-slate-400"><span>{yLabels[0]}</span><span>{yLabels[1]}</span></div>}
        <div>
          <svg width={cols * cell} height={rows * cell} className="rounded border border-slate-200 bg-slate-50">
            {grid.map((r, y) => r.map((v, x) => v ? (
              <rect key={`${x}-${y}`} x={x * cell} y={y * cell} width={cell} height={cell} fill="#4f46e5" fillOpacity={0.12 + 0.88 * Math.sqrt(v / max)}><title>{v}</title></rect>) : null))}
          </svg>
          {xLabels && <div className="flex justify-between text-[9px] text-slate-400"><span>{xLabels[0]}</span><span>{xLabels[1]}</span></div>}
        </div>
      </div>
      <div className="mt-0.5 text-[10px] text-slate-400">max {max.toLocaleString()} per cell · {grid.flat().reduce((a, b) => a + b, 0).toLocaleString()} total</div>
    </div>
  );
}

/** Horizontal labelled bars. */
export function Bars({ data, color = "#6366f1", max: maxIn, fmt }: { data: [string, number][]; color?: string; max?: number; fmt?: (v: number) => string }) {
  const max = maxIn ?? Math.max(1, ...data.map(([, v]) => v));
  if (!data.length) return <Empty>No data</Empty>;
  return (
    <div className="space-y-1">
      {data.map(([k, v]) => (
        <div key={k} className="flex items-center gap-2 text-xs">
          <span className="w-40 shrink-0 truncate text-slate-600" title={k}>{k}</span>
          <div className="h-3 flex-1 rounded bg-slate-100"><div className="h-3 rounded" style={{ width: `${(v / max) * 100}%`, background: color }} /></div>
          <span className="w-14 text-right tabular-nums text-slate-500">{fmt ? fmt(v) : v.toLocaleString()}</span>
        </div>
      ))}
    </div>
  );
}

/** Vertical histogram with edge labels. */
export function Histogram({ counts, edges, label, fmt = (x) => String(x) }: { counts: number[]; edges: number[]; label?: string; fmt?: (x: number) => string }) {
  const max = Math.max(1, ...counts);
  return (
    <div>
      {label && <div className="mb-1 text-xs font-semibold text-slate-600">{label}</div>}
      <div className="flex h-24 items-end gap-px rounded border border-slate-200 bg-slate-50 p-1">
        {counts.map((c, i) => <div key={i} className="flex-1 rounded-t bg-indigo-500" style={{ height: `${(c / max) * 100}%`, minHeight: c ? 2 : 0 }} title={`${fmt(edges[i])} – ${fmt(edges[i + 1])}: ${c}`} />)}
      </div>
      <div className="flex justify-between text-[9px] text-slate-400"><span>{fmt(edges[0])}</span><span>{fmt(edges[Math.floor(edges.length / 2)])}</span><span>{fmt(edges[edges.length - 1])}</span></div>
    </div>
  );
}

/** Image with normalised YOLO boxes [cx, cy, w, h] drawn on top. */
export function BoxedImage({ src, boxes = [], color = "border-fuchsia-500", caption }: { src: string; boxes?: number[][]; color?: string; caption?: ReactNode }) {
  return (
    <figure className="overflow-hidden rounded-md border border-slate-200 bg-slate-100">
      <div className="relative">
        <img src={src} className="block w-full" loading="lazy" alt="" />
        {boxes.map((b, i) => <div key={i} className={`absolute border-2 ${color}`} style={{ left: `${(b[0] - b[2] / 2) * 100}%`, top: `${(b[1] - b[3] / 2) * 100}%`, width: `${b[2] * 100}%`, height: `${b[3] * 100}%` }} />)}
      </div>
      {caption && <figcaption className="truncate px-1.5 py-1 text-[10px] text-slate-500">{caption}</figcaption>}
    </figure>
  );
}
