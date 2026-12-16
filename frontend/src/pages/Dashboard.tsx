import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, base, fmtTime, type Json } from "../api";
import { useLive } from "../live";
import { Badge, Card, Empty, ErrorBox, GpuWait, LineChart, Meter, PageHeader, Progress, Stat } from "../ui";

export function modelHeadline(m: Json): string {
  const ev = m?.metrics?.eval;
  if (ev) {
    const k = Object.keys(ev).find((x) => x.includes("unseen")) ?? Object.keys(ev)[0];
    if (k && ev[k]?.mAP50 != null) return `${k} mAP50 ${ev[k].mAP50.toFixed(3)}`;
  }
  const vb = m?.metrics?.val_best?.["metrics/mAP50(B)"];
  return vb != null ? `val mAP50 ${vb.toFixed(3)}` : "no metrics recorded";
}

export default function Dashboard() {
  const live = useLive();
  const [d, setD] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    const load = () => api.get("/api/dashboard").then((x) => { setD(x); setErr(null); }).catch((e) => setErr(e.message));
    load();
    const t = window.setInterval(load, 5000);
    return () => window.clearInterval(t);
  }, [live.version]);
  const g = live.system?.gpu, h = live.system?.host, lease = live.system?.gpu_lease;
  const exportsTotal = Object.values(d?.exports ?? {}).reduce((a: number, b) => a + (b as number), 0);
  const t = d?.training;
  return (
    <div data-testid="page-dashboard">
      <PageHeader title="Dashboard" sub="Live state of datasets, models, workers and the GPU on this machine." />
      <ErrorBox error={err} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <Card testid="card-datasets"><Stat label="Datasets" value={d?.datasets.count ?? "—"} sub={d ? `${d.datasets.images.toLocaleString()} images · ${d.datasets.ready} ready` : ""} /></Card>
        <Card testid="card-model"><Stat label="Active model" value={<span className="text-base">{d?.active_model?.name ?? "none"}</span>} sub={d?.active_model ? `${d.active_model.active_source === "approved" ? "approved in Studio" : "pipeline config default"} · ${modelHeadline(d.active_model)}` : "approve a trained model"} /></Card>
        <Card testid="card-training">
          <Stat label="Training" value={t ? <Badge status={t.status} /> : "—"} sub={t ? `${t.title}${t.progress?.epochs ? ` · epoch ${t.progress.epoch ?? 0}/${t.progress.epochs}` : ""}` : "no training jobs yet"} />
          {t && ["running", "waiting_gpu"].includes(t.status) && <Progress className="mt-2" value={t.progress?.fraction} />}
        </Card>
        <Card testid="card-videos"><Stat label="Processed videos" value={exportsTotal} sub={Object.entries(d?.exports ?? {}).map(([k, v]) => `${v} ${k}`).join(" · ") || "none yet"} /></Card>
      </div>
      <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card title={`GPU ${g?.name ? `· ${g.name}` : ""}`} testid="card-gpu" className="lg:col-span-2">
          {g && !g.error ? (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="space-y-3">
                <Meter label="VRAM" used={g.vram_used_mb} total={g.vram_total_mb} unit="MB" />
                <Meter label="Utilisation" used={g.util} total={100} unit="%" warn={2} />
                <div className="text-xs text-slate-500">{g.temp_c}°C · {g.power_w ?? "—"} W</div>
                <div className="text-xs">
                  GPU lease: {lease ? <span className="font-medium text-amber-700">held by {lease.owner} (pid {lease.pid})</span> : <span className="font-medium text-emerald-700">free</span>}
                </div>
              </div>
              <LineChart height={120} yMin={0} yMax={100} series={[{ name: "GPU util %", color: "#6366f1", points: live.gpuHistory }]} xLabel="samples" />
            </div>
          ) : <Empty>{g?.error ?? "No NVIDIA GPU detected (nvidia-smi unavailable)"}</Empty>}
        </Card>
        <Card title="Host" testid="card-host">
          {h ? (
            <div className="space-y-3">
              <Meter label="RAM" used={h.ram_used_mb} total={h.ram_total_mb} unit="MB" />
              <Meter label="CPU" used={h.cpu_percent} total={100} unit="%" warn={2} />
              <div className="text-xs text-slate-500">{h.cpus} CPUs · load {h.load1?.toFixed(2)} · disk free {h.disk_free_gb} GB</div>
            </div>
          ) : <Empty>Connecting…</Empty>}
        </Card>
      </div>
      <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Active jobs" testid="card-active">
          {d?.active_jobs?.length ? d.active_jobs.map((j: Json) => {
            const lj = live.jobs[j.id] ?? j;
            return (
              <div key={j.id} className="border-b border-slate-100 py-2 last:border-0">
                <div className="flex items-center justify-between gap-2 text-sm"><span className="truncate">#{j.id} {lj.title}</span><Badge status={lj.status} /></div>
                <Progress className="mt-1.5" value={lj.progress?.fraction} />
                <GpuWait job={lj} />
              </div>
            );
          }) : <Empty>No jobs running. Start one from <Link className="text-indigo-600" to="/processing">Video Processing</Link> or <Link className="text-indigo-600" to="/training">Training</Link>.</Empty>}
        </Card>
        <Card title="Recent activity" testid="card-activity">
          {d?.recent_events?.length ? (
            <ul className="max-h-80 space-y-1.5 overflow-auto text-sm">
              {d.recent_events.map((e: Json) => (
                <li key={e.id} className="flex gap-2">
                  <span className="w-36 shrink-0 text-xs text-slate-400">{fmtTime(e.ts)}</span>
                  <span className={e.level === "error" ? "text-red-600" : e.level === "warning" ? "text-amber-700" : ""}>
                    {e.job_id ? <span className="text-slate-400">#{e.job_id} {e.title ? base(e.title) : e.kind}: </span> : null}{e.message}
                  </span>
                </li>
              ))}
            </ul>
          ) : <Empty>No activity yet</Empty>}
        </Card>
      </div>
    </div>
  );
}
