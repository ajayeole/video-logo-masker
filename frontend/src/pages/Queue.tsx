import { useEffect, useState } from "react";
import { api, fmtDur, fmtTime, type Json } from "../api";
import { useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, PageHeader, Progress } from "../ui";

function Spark({ pts, max }: { pts: number[][]; max: number }) {
  if (!pts?.length) return <span className="text-slate-300">—</span>;
  const W = 120, H = 24, t1 = pts[pts.length - 1][0] || 1;
  const d = pts.map((p) => `${(p[0] / t1) * W},${H - (p[1] / (max || 1)) * H}`).join(" ");
  return <svg width={W} height={H} className="inline-block"><polyline points={d} fill="none" stroke="#6366f1" strokeWidth="1.5" /></svg>;
}

function Admission({ r, free }: { r: Json; free: number | null }) {
  if (!r.uses_gpu) return <span className="text-xs text-slate-400">CPU</span>;
  const w = r.gpu_wait;
  let txt = "";
  if (r.status === "running" || r.status === "starting") txt = "on the GPU";
  else if (w?.reason === "queue") txt = `waiting its turn behind #${w.ahead?.id} (${w.ahead?.kind})`;
  else if (w?.reason === "vram") txt = `waiting for VRAM: ${Math.round(w.free_mb)} MB free < ${Math.round(w.need_mb)} MB`;
  else if (w?.reason === "gpu_lease") txt = `GPU busy: ${w.holder?.owner ?? "other"} (pid ${w.holder?.pid ?? "?"})`;
  else if (free != null) txt = free >= r.need_mb ? `fits now (${Math.round(free)} MB free)` : `would wait (${Math.round(free)} MB free)`;
  return <span className="text-xs">{txt}</span>;
}

export default function Queue() {
  const [q, setQ] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  const [edit, setEdit] = useState<Record<string, string>>({});
  const { version } = useLive();
  const load = () => api.get("/api/queue").then((x) => { setQ(x); setErr(null); }).catch((e) => setErr(e.message));
  useEffect(() => { load(); const t = window.setInterval(load, 3000); return () => window.clearInterval(t); }, [version]);
  const act = async (fn: () => Promise<unknown>) => { try { await fn(); await load(); } catch (e) { setErr((e as Error).message); } };
  if (!q) return <div data-testid="page-queue"><ErrorBox error={err} /></div>;
  const g = q.system?.gpu ?? {};
  const free = g.vram_free_mb ?? null;
  const hold = q.system?.gpu_lease;
  return (
    <div data-testid="page-queue">
      <PageHeader title="GPU Queue" sub="One GPU, one job at a time. Jobs are admitted by queue policy, priority and free VRAM; nothing running is ever pre-empted." />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <div className="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card title="Scheduling policy" className="lg:col-span-2" testid="policy">
          <div className="space-y-2">
            {Object.entries(q.policies as Record<string, string>).map(([k, d]) => (
              <label key={k} className="flex cursor-pointer items-start gap-2 text-sm">
                <input type="radio" name="policy" data-testid={`policy-${k}`} checked={q.policy === k} className="mt-1 w-auto"
                  onChange={() => act(() => api.request("PUT", "/api/scheduler", { policy: k }))} />
                <span><span className="font-medium">{k.replace("_", " ")}</span>{q.policy === k && <span className="ml-2 rounded bg-indigo-50 px-1.5 text-xs text-indigo-700">active</span>}<br /><span className="text-xs text-slate-500">{d}</span></span>
              </label>))}
          </div>
          <p className="mt-3 text-xs text-slate-500">Default VRAM admission thresholds: {Object.entries(q.vram_defaults_mb).map(([k, v]) => `${k} ${v} MB`).join(" · ")}. Override per job below (e.g. a small model needs less).</p>
        </Card>
        <Card title="GPU now" testid="gpu-now">
          <div className="space-y-1 text-sm">
            <div>{g.name ?? "no GPU"}</div>
            <div className="text-xs text-slate-500">VRAM {Math.round(g.vram_used_mb ?? 0)} / {Math.round(g.vram_total_mb ?? 0)} MB used · {Math.round(free ?? 0)} MB free · util {g.util ?? "—"}%</div>
            <Progress value={g.vram_total_mb ? g.vram_used_mb / g.vram_total_mb : null} />
            <div className="text-xs" data-testid="lease-holder">Lease: {hold ? `${hold.owner} (pid ${hold.pid})` : "free"}</div>
            <div className="text-xs text-slate-500">Next GPU admissions: {q.gpu_order.length ? q.gpu_order.map((i: number) => `#${i}`).join(" → ") : "none waiting"}</div>
          </div>
        </Card>
      </div>
      <Card title={`Active jobs (${q.jobs.length})`} testid="queue-active">
        {q.jobs.length ? (
          <table data-testid="queue-table">
            <thead><tr><th>#</th><th>Job</th><th>Queue</th><th>Status</th><th>Priority</th><th>Order</th><th>VRAM need</th><th>Admission</th><th /></tr></thead>
            <tbody>{q.jobs.map((r: Json) => {
              const queued = r.status === "queued", pending = queued || r.status === "waiting_gpu";
              const pk = `p${r.id}`, vk = `v${r.id}`;
              return (
                <tr key={r.id} data-testid={`qrow-${r.id}`}>
                  <td className="text-xs">{r.id}</td>
                  <td className="text-xs">{r.title}<div className="text-slate-400">{r.kind} · {fmtTime(r.created)}</div>{r.fraction != null && r.status === "running" && <Progress className="mt-1 w-32" value={r.fraction} />}</td>
                  <td className="text-xs">{r.queue} #{r.position + 1}</td>
                  <td><Badge status={r.status} /></td>
                  <td>{pending ? <span className="flex items-center gap-1">
                    <input data-testid={`prio-${r.id}`} className="w-14 !py-0.5 text-xs" value={edit[pk] ?? String(r.priority ?? 0)} onChange={(e) => setEdit({ ...edit, [pk]: e.target.value })} />
                    <Button kind="ghost" className="!px-1.5 !py-0 text-xs" data-testid={`setprio-${r.id}`} onClick={() => act(() => api.post(`/api/jobs/${r.id}/priority`, { priority: Number(edit[pk] ?? r.priority ?? 0) }))}>set</Button></span>
                    : <span className="text-xs">{r.priority ?? 0}</span>}</td>
                  <td>{queued && <span className="flex gap-1">
                    <Button kind="ghost" className="!px-1.5 !py-0" data-testid={`up-${r.id}`} title="move up" onClick={() => act(() => api.post(`/api/jobs/${r.id}/move`, { direction: "up" }))}>▲</Button>
                    <Button kind="ghost" className="!px-1.5 !py-0" data-testid={`down-${r.id}`} title="move down" onClick={() => act(() => api.post(`/api/jobs/${r.id}/move`, { direction: "down" }))}>▼</Button></span>}</td>
                  <td>{r.uses_gpu ? (pending ? <span className="flex items-center gap-1">
                    <input data-testid={`vram-${r.id}`} className="w-20 !py-0.5 text-xs" value={edit[vk] ?? String(Math.round(r.need_mb))} onChange={(e) => setEdit({ ...edit, [vk]: e.target.value })} />
                    <Button kind="ghost" className="!px-1.5 !py-0 text-xs" data-testid={`setvram-${r.id}`} onClick={() => act(() => api.post(`/api/jobs/${r.id}/vram`, { vram_need_mb: Number(edit[vk]) || null }))}>set</Button></span>
                    : <span className="text-xs">{Math.round(r.need_mb)} MB</span>) : null}
                    {r.uses_gpu && q.typical[r.kind]?.peak_vram_mb_max && <div className="text-[10px] text-slate-400">past peak {Math.round(q.typical[r.kind].peak_vram_mb_max)} MB (whole GPU)</div>}</td>
                  <td data-testid={`adm-${r.id}`}><Admission r={r} free={free} /></td>
                  <td><Button kind="danger" className="!py-0.5" data-testid={`cancel-${r.id}`} onClick={() => act(() => api.post(`/api/jobs/${r.id}/cancel`))}>Cancel</Button></td>
                </tr>);
            })}</tbody>
          </table>) : <Empty>No queued or running jobs.</Empty>}
      </Card>
      <Card title="GPU job history" className="mt-4" testid="gpu-history">
        {q.history.length ? (
          <table data-testid="history-table">
            <thead><tr><th>#</th><th>Job</th><th>Status</th><th>Waited</th><th>On GPU</th><th>Peak VRAM (GPU)</th><th>Avg util</th><th>Need</th><th>VRAM over time</th></tr></thead>
            <tbody>{q.history.map((h: Json) => (
              <tr key={h.id} data-testid={`hist-${h.id}`}>
                <td className="text-xs">{h.id}</td><td className="text-xs">{h.title}<div className="text-slate-400">{h.kind} · {fmtTime(h.started)}</div></td>
                <td><Badge status={h.status} /></td><td className="text-xs">{fmtDur(h.gpu?.wait_s)}</td><td className="text-xs">{fmtDur(h.gpu?.run_s)}</td>
                <td className="text-xs">{h.gpu?.peak_vram_mb != null ? `${Math.round(h.gpu.peak_vram_mb)} MB` : "—"}</td>
                <td className="text-xs">{h.gpu?.avg_util != null ? `${h.gpu.avg_util}%` : "—"}</td><td className="text-xs">{h.gpu?.need_mb ? `${Math.round(h.gpu.need_mb)} MB` : "—"}</td>
                <td><Spark pts={h.gpu?.samples ?? []} max={g.vram_total_mb ?? 1} /></td>
              </tr>))}</tbody>
          </table>) : <Empty>No GPU jobs recorded yet (history is kept from Milestone 2 on).</Empty>}
      </Card>
    </div>
  );
}
