import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, fmtDur, fmtTime, isActive, type Dataset, type Job, type Json, type Model } from "../api";
import { useJobs, useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, Field, GpuWait, JobLog, LineChart, PageHeader, Progress } from "../ui";

const AUG_KEYS: [string, string, number][] = [["mixup", "Mixup", 0.05], ["fliplr", "Horizontal flip p", 0.01], ["hsv_s", "HSV saturation", 0.1],
  ["hsv_v", "HSV value", 0.1], ["scale", "Scale (multi-scale)", 0.1], ["translate", "Translate", 0.05], ["degrees", "Rotation°", 1]];

function NewExperiment({ datasets, models, onStarted }: { datasets: Dataset[]; models: Model[]; onStarted: (j: Job) => void }) {
  const [params] = useSearchParams();
  const [defaults, setDefaults] = useState<Json>(null);
  const [name, setName] = useState(`exp_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`);
  const [dsIds, setDsIds] = useState<number[]>(() => (params.get("datasets") ?? "").split(",").filter(Boolean).map(Number));
  const [baseId, setBaseId] = useState<number | "">("");
  const [hp, setHp] = useState<Record<string, Json>>({});
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.get("/api/train/defaults").then((d) => { setDefaults(d); const t = d.train; setHp({ epochs: t.epochs, batch: t.batch, imgsz: t.imgsz, lr0: t.lr0 ?? 0.01, patience: t.patience, optimizer: t.optimizer ?? "auto", cos_lr: !!t.cos_lr, cache: t.cache ?? false, mosaic: t.mosaic ?? 1, close_mosaic: t.close_mosaic ?? 10, ...Object.fromEntries(AUG_KEYS.map(([k]) => [k, t[k] ?? 0])) }); }).catch((e) => setErr(e.message)); }, []);
  useEffect(() => { if (baseId === "" && models.length) { const s = models.find((m) => m.name === "yolo11s") ?? models.find((m) => m.kind === "pretrained"); if (s) setBaseId(s.id); } }, [models, baseId]);
  const set = (k: string, v: Json) => setHp((h) => ({ ...h, [k]: v }));
  const num = (k: string, label: string, step = 1, hint?: string) => (
    <Field label={label} hint={hint}><input data-testid={`hp-${k}`} type="number" step={step} value={hp[k] ?? ""} onChange={(e) => set(k, e.target.value === "" ? "" : Number(e.target.value))} /></Field>);
  const ready = datasets.filter((d) => d.status === "ready");
  const start = async () => {
    setBusy(true); setErr(null);
    try {
      const clean = Object.fromEntries(Object.entries(hp).filter(([, v]) => v !== ""));
      if (clean.cache === "false") clean.cache = false;
      const j = await api.post<Job>("/api/train", { name, dataset_ids: dsIds, base_model_id: baseId, hyperparameters: clean });
      onStarted(j);
      setName(`exp_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const trainImgs = ready.filter((d) => dsIds.includes(d.id)).reduce((a, d) => a + (d.stats?.counts?.train?.images ?? 0), 0);
  return (
    <Card title="New training experiment" testid="new-experiment">
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="space-y-3">
          <Field label="Experiment name"><input data-testid="exp-name" value={name} onChange={(e) => setName(e.target.value)} /></Field>
          <Field label="Pretrained / base checkpoint" hint="COCO-pretrained YOLO11 for transfer learning, or fine-tune a trained logo model">
            <select data-testid="base-model" value={baseId} onChange={(e) => setBaseId(Number(e.target.value))}>
              {models.filter((m) => m.exists !== false).map((m) => <option key={m.id} value={m.id}>{m.name} ({m.kind})</option>)}
            </select>
          </Field>
          <div>
            <div className="mb-1 text-sm font-medium text-slate-600">Datasets <span className="text-xs font-normal text-slate-400">train splits are merged; val splits are merged; test/extra splits become evaluation sets</span></div>
            <div className="max-h-48 space-y-1 overflow-auto rounded-md border border-slate-200 p-2">
              {ready.map((d) => (
                <label key={d.id} className="flex flex-wrap items-center gap-x-2 text-sm">
                  <input type="checkbox" data-testid={`ds-${d.name}`} checked={dsIds.includes(d.id)} onChange={(e) => setDsIds((s) => (e.target.checked ? [...s, d.id] : s.filter((x) => x !== d.id)))} />
                  <span className="font-medium">{d.name}</span>
                  <span className="w-full pl-6 text-xs text-slate-400">{Object.entries(d.stats?.counts ?? {}).map(([s, v]: [string, Json]) => `${s} ${v.images}`).join(" · ")}</span>
                </label>
              ))}
              {!ready.length && <span className="text-xs text-slate-400">No ready datasets.</span>}
            </div>
            <div className="mt-1 text-xs text-slate-500">{trainImgs.toLocaleString()} training images selected</div>
          </div>
        </div>
        <div className="grid grid-cols-2 content-start gap-3">
          {num("epochs", "Epochs")}
          {num("batch", "Batch size", 1, "-1 = auto")}
          {num("imgsz", "Image size", 32, "multiple of 32")}
          {num("lr0", "Learning rate (lr0)", 0.001)}
          {num("patience", "Early-stop patience")}
          <Field label="Optimizer"><select value={hp.optimizer ?? "auto"} onChange={(e) => set("optimizer", e.target.value)}>{["auto", "SGD", "AdamW", "Adam"].map((o) => <option key={o}>{o}</option>)}</select></Field>
          <Field label="Image cache"><select value={String(hp.cache)} onChange={(e) => set("cache", e.target.value === "false" ? false : e.target.value)}><option value="false">off</option><option value="ram">RAM</option><option value="disk">disk</option></select></Field>
          <label className="mt-6 flex items-center gap-2 text-sm"><input type="checkbox" checked={!!hp.cos_lr} onChange={(e) => set("cos_lr", e.target.checked)} />Cosine LR</label>
        </div>
        <div className="grid grid-cols-2 content-start gap-3">
          <label className="col-span-2 flex items-center gap-2 text-sm"><input type="checkbox" data-testid="aug-mosaic" checked={Number(hp.mosaic) > 0} onChange={(e) => set("mosaic", e.target.checked ? 1.0 : 0.0)} />Mosaic augmentation</label>
          {num("close_mosaic", "Disable mosaic for last N epochs")}
          {AUG_KEYS.map(([k, l, st]) => <div key={k}>{num(k, l, st)}</div>)}
        </div>
      </div>
      <div className="mt-4 flex items-center justify-between">
        <span className="text-xs text-slate-500">Runs on the training worker. If the GPU is busy (video processing or another run) the job waits; it needs {defaults?.min_free_vram_mb ?? "?"} MB free VRAM.</span>
        <Button kind="primary" data-testid="start-training" disabled={busy || !dsIds.length || baseId === "" || !name} onClick={start}>Start training</Button>
      </div>
    </Card>
  );
}

function JobDetail({ job }: { job: Job }) {
  const [m, setM] = useState<Json>(null);
  const { version } = useLive();
  const active = isActive(job);
  useEffect(() => {
    if (job.kind !== "train") return;
    let stop = false;
    const load = () => api.get(`/api/jobs/${job.id}/metrics`).then((d) => !stop && setM(d)).catch(() => {});
    load();
    const t = active ? window.setInterval(load, 5000) : undefined;
    return () => { stop = true; window.clearInterval(t); };
  }, [job.id, active, version, job.kind]);
  const ep: Json[] = m?.epochs ?? [];
  const col = (k: string) => ep.map((r) => (r[k] == null ? null : r[k]));
  const res: Json[] = m?.resources ?? [];
  const cancel = () => api.post(`/api/jobs/${job.id}/cancel`);
  const resume = () => api.post(`/api/jobs/${job.id}/resume`).catch((e) => alert(e.message));
  const p = job.progress ?? {};
  return (
    <Card testid="job-detail" title={<span>#{job.id} {job.title} <Badge status={job.status} /></span>}
      actions={<>
        {active && <Button kind="danger" data-testid="cancel-job" disabled={!!job.cancel_requested} onClick={cancel}>{job.cancel_requested ? "Cancelling…" : "Cancel"}</Button>}
        {job.kind === "train" && ["cancelled", "interrupted", "error"].includes(job.status) && <Button data-testid="resume-job" onClick={resume}>Resume from last epoch</Button>}
      </>}>
      <div className="mb-3 grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
        <div><div className="text-xs text-slate-500">Epoch</div>{p.epoch ?? 0} / {p.epochs ?? "—"}{p.losses && <div className="text-[11px] text-slate-500" data-testid="live-losses">box {p.losses["train/box_loss"]?.toFixed(3)} · cls {p.losses["train/cls_loss"]?.toFixed(3)}{p.metrics?.["metrics/mAP50(B)"] != null ? ` · mAP50 ${p.metrics["metrics/mAP50(B)"].toFixed(3)}` : ""}</div>}</div>
        <div><div className="text-xs text-slate-500">Started</div>{fmtTime(job.started)}</div>
        <div><div className="text-xs text-slate-500">Duration</div>{fmtDur(job.started ? (job.finished ?? Date.now() / 1000) - job.started : null)}</div>
        <div><div className="text-xs text-slate-500">Run dir</div><span className="break-all font-mono text-[11px]">{p.run_dir ?? "—"}</span></div>
      </div>
      <Progress value={p.fraction} />
      <GpuWait job={job} />
      {job.error && <ErrorBox error={job.error} />}
      {job.kind === "train" && (
        <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
          <div><div className="mb-1 text-xs font-semibold text-slate-600">Losses</div>
            <LineChart xLabel="epoch" series={[{ name: "train box", color: "#6366f1", points: col("train/box_loss") }, { name: "train cls", color: "#f59e0b", points: col("train/cls_loss") }, { name: "val box", color: "#10b981", points: col("val/box_loss") }, { name: "val cls", color: "#ef4444", points: col("val/cls_loss") }]} /></div>
          <div><div className="mb-1 text-xs font-semibold text-slate-600">Validation metrics</div>
            <LineChart xLabel="epoch" yMin={0} yMax={1} series={[{ name: "mAP50", color: "#6366f1", points: col("metrics/mAP50(B)") }, { name: "mAP50-95", color: "#10b981", points: col("metrics/mAP50-95(B)") }, { name: "precision", color: "#f59e0b", points: col("metrics/precision(B)") }, { name: "recall", color: "#ef4444", points: col("metrics/recall(B)") }]} /></div>
          <div><div className="mb-1 text-xs font-semibold text-slate-600">GPU during training</div>
            <LineChart xLabel="samples" yMin={0} series={[{ name: "GPU util %", color: "#6366f1", points: res.map((r) => r.gpu_util) }, { name: "VRAM GB", color: "#ef4444", points: res.map((r) => (r.vram_used_mb == null ? null : r.vram_used_mb / 1024)) }]} /></div>
        </div>
      )}
      {job.result?.eval && (
        <div className="mt-4"><div className="mb-1 text-xs font-semibold text-slate-600">Evaluation (best checkpoint)</div>
          <table><thead><tr><th>Set</th><th>Images</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50-95</th><th>FP image rate @0.25</th></tr></thead>
            <tbody>{Object.entries(job.result.eval).map(([k, v]: [string, Json]) => <tr key={k}><td>{k}</td><td>{v.images}</td><td>{v.precision?.toFixed(3)}</td><td>{v.recall?.toFixed(3)}</td><td>{v.mAP50?.toFixed(3)}</td><td>{v.mAP50_95?.toFixed(3)}</td><td>{v["at_conf_0.25"]?.fp_image_rate?.toFixed?.(3) ?? "—"}</td></tr>)}</tbody></table>
          {job.result.checkpoint && <div className="mt-2 text-xs text-slate-500">Checkpoint: <span className="font-mono">{job.result.checkpoint}</span> (model #{job.result.model_id})</div>}
        </div>
      )}
      <div className="mt-4"><div className="mb-1 text-xs font-semibold text-slate-600">Log</div><JobLog job={job} /></div>
    </Card>
  );
}

export default function Training() {
  const [models, setModels] = useState<Model[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selId, setSelId] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { version } = useLive();
  const jobs = useJobs(["train", "eval"]);
  const load = () => Promise.all([api.get<Model[]>("/api/models").then(setModels), api.get<Dataset[]>("/api/datasets").then(setDatasets)]).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [version]);
  const sel = useMemo(() => jobs.find((j) => j.id === selId) ?? jobs[0], [jobs, selId]);
  return (
    <div data-testid="page-training">
      <PageHeader title="Training" sub="Train YOLO11 logo_watermark detectors and follow live losses, metrics and GPU use." />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <NewExperiment datasets={datasets} models={models} onStarted={(j) => setSelId(j.id)} />
      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-4">
        <Card title="Training & evaluation jobs" className="xl:col-span-1" testid="train-jobs">
          {jobs.length ? jobs.map((j) => (
            <button key={j.id} onClick={() => setSelId(j.id)} className={`mb-1 block w-full rounded-md px-2 py-1.5 text-left text-sm ${sel?.id === j.id ? "bg-indigo-50" : "hover:bg-slate-50"}`}>
              <div className="flex items-center justify-between gap-2"><span className="truncate">#{j.id} {j.title}</span><Badge status={j.status} /></div>
              {isActive(j) && <Progress className="mt-1" value={j.progress?.fraction} />}
            </button>
          )) : <Empty>No training jobs yet</Empty>}
        </Card>
        <div className="xl:col-span-3">{sel ? <JobDetail job={sel} /> : <Card><Empty>Start an experiment to see live metrics.</Empty></Card>}</div>
      </div>
      <Card className="mt-4" testid="models-link"><div className="flex items-center justify-between text-sm"><span>Trained checkpoints are versioned on the <b>Models</b> page (lineage, approve / roll back, notes, export). Compare runs on <b>Experiments</b>.</span><span className="flex gap-2"><Link className="text-indigo-600 hover:underline" to="/experiments">Experiments →</Link><Link className="text-indigo-600 hover:underline" to="/models">Models →</Link></span></div></Card>
    </div>
  );
}
