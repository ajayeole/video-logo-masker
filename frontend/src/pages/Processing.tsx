import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, base, fmtDur, isActive, type Job, type Json, type Model } from "../api";
import { useJobs } from "../live";
import { MaskControls, maskSummaryFromSettings, relevantMask } from "../MaskControls";
import { PathPicker, type PickMode } from "../PathPicker";
import { Badge, Button, Card, Empty, ErrorBox, Field, GpuWait, PageHeader, Progress } from "../ui";

type Kind = "number" | "bool" | "select";
const GROUPS: [string, [string, string, Kind, (string | number)[]?, number?][]][] = [
  ["Detection", [["detector.conf", "Detector confidence", "number", undefined, 0.01], ["temporal.det_conf", "Track confidence", "number", undefined, 0.01],
    ["temporal.new_track_conf", "New-track confidence", "number", undefined, 0.01], ["sample_every_n_frames", "Detect every N frames", "number", undefined, 1]]],
  ["Temporal verification & tracking", [["temporal.min_hits", "Min detector hits", "number", undefined, 1], ["temporal.min_duration_s", "Min duration (s)", "number", undefined, 0.1],
    ["temporal.lost_timeout_s", "Lost timeout (s)", "number", undefined, 0.1], ["temporal.max_gap_s", "Max gap to bridge (s)", "number", undefined, 0.1],
    ["temporal.smooth_window", "Box smoothing window", "number", undefined, 1], ["temporal.reacquire", "Reacquire after disappearance", "bool"],
    ["temporal.allow_position_change", "Allow position change", "bool"], ["temporal.verify_presence", "OpenCV presence verification", "bool"]]],
  ["Mask timing & box growth", [["temporal.box_pad_frac", "Box padding (fraction of box)", "number", undefined, 0.01], ["temporal.box_pad_px", "Box padding (px)", "number", undefined, 1],
    ["temporal.pre_pad_s", "Start early (s)", "number", undefined, 0.05], ["temporal.post_pad_s", "End late (s)", "number", undefined, 0.05]]],
  ["Output & encoding", [["output_container", "Output container", "select", ["same", "mp4", "mkv", "mov", "webm", "avi"]],
    ["encode.video_codec", "Video codec", "select", ["auto", "libx264", "h264_nvenc", "libx265", "libvpx-vp9", "av1_nvenc"]], ["encode.crf", "x264 CRF (quality)", "number", undefined, 1],
    ["encode.prefer_nvenc", "Prefer NVENC for auto codec", "bool"], ["no_target_action", "If no logo verified", "select", ["copy", "skip"]], ["overwrite", "Overwrite existing outputs", "bool"]]],
];

export function VideoJobCard({ job }: { job: Job }) {
  const p = job.progress ?? {};
  return (
    <div className="border-b border-slate-100 py-3 last:border-0" data-testid="video-job">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0 text-sm"><span className="font-medium">#{job.id} {job.title}</span>
          <span className="ml-2 rounded bg-slate-100 px-1.5 text-[11px] text-slate-600" data-testid="job-mask">mask: {maskSummaryFromSettings(job.params?.settings) ?? "config default"}</span>
          <span className="ml-2 text-xs text-slate-500">{p.videos_total ? `${p.videos_done ?? 0}/${p.videos_total} videos` : ""} {p.current ? `· ${base(p.current)} · ${p.stage ?? ""}` : ""}</span></div>
        <div className="flex items-center gap-2"><Badge status={job.status} />
          {isActive(job) && <Button kind="danger" className="!py-0.5" data-testid="cancel-video" disabled={!!job.cancel_requested} onClick={() => api.post(`/api/jobs/${job.id}/cancel`)}>{job.cancel_requested ? "Cancelling…" : "Cancel"}</Button>}</div>
      </div>
      {isActive(job) && <Progress className="mt-2" value={p.fraction} />}
      <GpuWait job={job} />
      {job.error && <ErrorBox error={job.error} />}
      {!!job.result?.results?.length && (
        <table className="mt-2"><tbody>{job.result.results.map((r: Json) => (
          <tr key={r.export_id ?? r.input}><td className="text-xs">{base(r.input)}</td><td><Badge status={r.status} /></td>
            <td className="text-xs">{r.speed_vs_realtime ? `${r.speed_vs_realtime}× realtime` : ""}</td>
            <td className="text-xs text-red-600">{r.error ?? ""}</td>
            <td className="text-right">{r.export_id && <Link className="text-xs text-indigo-600" data-testid="view-export" to={`/exports?id=${r.export_id}`}>Preview & details →</Link>}</td></tr>))}</tbody></table>
      )}
      {job.result && <div className="mt-1 text-xs text-slate-400">took {fmtDur(job.result.elapsed_s)} · model {job.result.model?.name} · output {job.result.output_dir}</div>}
    </div>
  );
}

export default function Processing() {
  const [defaults, setDefaults] = useState<Json>(null);
  const [vals, setVals] = useState<Record<string, Json>>({});
  const [models, setModels] = useState<Model[]>([]);
  const [modelId, setModelId] = useState<number | "">("");
  const [inputs, setInputs] = useState<string[]>([]);
  const [typed, setTyped] = useState("");
  const [recursive, setRecursive] = useState(false);
  const [outDir, setOutDir] = useState("");
  const [pick, setPick] = useState<PickMode | "outdir" | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [probe, setProbe] = useState<Record<string, Json>>({});
  const jobs = useJobs(["video"]);
  useEffect(() => {
    api.get("/api/process/defaults").then((d) => { setDefaults(d); setVals({ ...d.settings }); setOutDir(d.output_dir); }).catch((e) => setErr(e.message));
    api.get<Model[]>("/api/models").then((m) => { const t = m.filter((x) => x.kind === "trained" && x.exists !== false); setModels(t); const a = t.find((x) => x.active) ?? t[0]; if (a) setModelId(a.id); }).catch((e) => setErr(e.message));
  }, []);
  const add = (ps: string[]) => {
    setInputs((cur) => [...cur, ...ps.filter((p) => !cur.includes(p))]);
    for (const p of ps) if (/\.[a-z0-9]{2,4}$/i.test(p)) api.get(`/api/videos/probe?path=${encodeURIComponent(p)}`).then((r) => setProbe((x) => ({ ...x, [p]: r }))).catch((e) => setProbe((x) => ({ ...x, [p]: { error: e.message } })));
  };
  const changed = useMemo(() => {
    const out: Record<string, Json> = {};
    if (!defaults) return out;
    for (const [k, v] of Object.entries(vals)) {
      const d = defaults.settings[k];
      if (JSON.stringify(v) !== JSON.stringify(d)) out[k] = v;
    }
    return out;
  }, [vals, defaults]);
  const start = async () => {
    setBusy(true); setErr(null);
    const settings = relevantMask(changed, String(vals["mask.type"] ?? "solid"));
    try { await api.post("/api/process", { inputs, recursive, model_id: modelId || null, settings, output_dir: outDir || null }); }
    catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const set = (k: string, v: Json) => setVals((s) => ({ ...s, [k]: v }));
  return (
    <div data-testid="page-processing">
      <PageHeader title="Video Processing" sub="Detect the channel logo / watermark, verify it over time, track it and cover it with a solid colour, a blur or pixelation. Runs on the video worker." />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="space-y-4 xl:col-span-2">
          <Card title="1 · Input videos" actions={<><Button data-testid="add-videos" onClick={() => setPick("videos")}>Add videos…</Button><Button onClick={() => setPick("folder")}>Add folder…</Button></>}>
            <div className="mb-3 flex gap-2">
              <input data-testid="input-path" className="flex-1 font-mono text-xs" placeholder="…or paste a file/folder path on this machine" value={typed} onChange={(e) => setTyped(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && typed) { add([typed.trim()]); setTyped(""); } }} />
              <Button data-testid="add-path" disabled={!typed} onClick={() => { add([typed.trim()]); setTyped(""); }}>Add</Button>
            </div>
            {inputs.length ? (
              <table data-testid="inputs"><tbody>{inputs.map((p) => (
                <tr key={p}><td className="break-all font-mono text-xs">{p}</td>
                  <td className="whitespace-nowrap text-xs text-slate-500">{probe[p]?.error ? <span className="text-red-600">{probe[p].error}</span> : probe[p] ? `${probe[p].width}×${probe[p].height} · ${probe[p].fps_float?.toFixed?.(2)} fps · ${fmtDur(probe[p].duration)} · ${probe[p].codec} · ${probe[p].audio?.length ?? 0} audio` : /\.[a-z0-9]{2,4}$/i.test(p) ? "" : "folder"}</td>
                  <td className="text-right"><Button kind="ghost" className="!px-1.5 !py-0" onClick={() => setInputs((s) => s.filter((x) => x !== p))}>✕</Button></td></tr>))}</tbody></table>
            ) : <Empty>Add one or more videos (MP4, MOV, MKV, AVI, WebM, …) or a folder for batch processing.</Empty>}
            <label className="mt-3 flex items-center gap-2 text-sm"><input type="checkbox" checked={recursive} onChange={(e) => setRecursive(e.target.checked)} />Include sub-folders</label>
          </Card>
          <Card title="2 · Settings" actions={Object.keys(changed).length ? <Button kind="ghost" onClick={() => defaults && setVals({ ...defaults.settings })}>Reset {Object.keys(changed).length} change(s)</Button> : null}>
            <div className="mb-4 grid grid-cols-1 gap-3 md:grid-cols-2">
              <Field label="Model" hint="trained logo_watermark checkpoints"><select data-testid="model-select" value={modelId} onChange={(e) => setModelId(Number(e.target.value))}>{models.map((m) => <option key={m.id} value={m.id}>{m.name}{m.active ? " (active)" : ""}</option>)}</select></Field>
              <Field label="Output folder"><div className="flex gap-1"><input data-testid="output-dir" className="flex-1 font-mono text-xs" value={outDir} onChange={(e) => setOutDir(e.target.value)} /><Button onClick={() => setPick("outdir")}>…</Button></div></Field>
            </div>
            {defaults && <MaskControls vals={vals} set={set} video={inputs.find((p) => /\.[a-z0-9]{2,4}$/i.test(p))} />}
            {GROUPS.map(([g, fields]) => (
              <details key={g} open={g === "Detection"} className="mb-2 rounded-md border border-slate-100 p-3">
                <summary className="cursor-pointer text-sm font-medium text-slate-700">{g}</summary>
                <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
                  {fields.map(([k, l, kind, opts, step]) => kind === "bool" ? (
                    <label key={k} className="flex items-center gap-2 text-sm"><input type="checkbox" checked={!!vals[k]} onChange={(e) => set(k, e.target.checked)} />{l}</label>
                  ) : kind === "select" ? (
                    <Field key={k} label={l}><select value={String(vals[k] ?? opts![0])} onChange={(e) => set(k, e.target.value)}>{opts!.map((o) => <option key={o}>{o}</option>)}</select></Field>
                  ) : (
                    <Field key={k} label={l}><input type="number" step={step} value={vals[k] ?? ""} onChange={(e) => set(k, e.target.value === "" ? null : Number(e.target.value))} /></Field>
                  ))}
                </div>
              </details>
            ))}
            <p className="text-xs text-slate-400">Defaults come from configs/mvp_pipeline.yaml; only changed values are sent as overrides. Audio is stream-copied when the container allows it; resolution, frame rate and duration are preserved and every output is validated.</p>
          </Card>
          <div className="flex justify-end"><Button kind="primary" data-testid="start-processing" disabled={busy || !inputs.length || modelId === ""} onClick={start}>Start masking {inputs.length ? `(${inputs.length} input${inputs.length > 1 ? "s" : ""})` : ""}</Button></div>
        </div>
        <Card title="Processing jobs" testid="video-jobs">
          {jobs.length ? jobs.slice(0, 15).map((j) => <VideoJobCard key={j.id} job={j} />) : <Empty>No video jobs yet</Empty>}
          {jobs.some((j) => j.result?.counts) && <div className="mt-2 text-xs text-slate-400">masked fraction & outputs: see <Link className="text-indigo-600" to="/exports">Export & History</Link></div>}
        </Card>
      </div>
      <PathPicker open={!!pick} mode={pick === "outdir" ? "folder" : (pick ?? "videos")} onClose={() => setPick(null)} onPick={(p) => (pick === "outdir" ? setOutDir(p[0]) : add(p))} />
    </div>
  );
}
