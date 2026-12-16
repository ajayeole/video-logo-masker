import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, isActive, type Json } from "../api";
import { useJobs, useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, Field, PageHeader, Progress } from "../ui";

const STYLE_HELP: Record<string, string> = {
  original: "logo colours as-is", white: "white silhouette", dark: "dark silhouette", gray: "greyscale",
  tint: "random colour tint", outline_white: "white outline only",
};

function Slider({ id, label, v, set, min, max, step, hint }: { id: string; label: string; v: number; set: (x: number) => void; min: number; max: number; step: number; hint?: string }) {
  return (
    <Field label={`${label}: ${v}`} hint={hint}>
      <input type="range" data-testid={`f-${id}`} min={min} max={max} step={step} value={v} onChange={(e) => set(Number(e.target.value))} className="border-0 p-0" />
    </Field>
  );
}

function Range({ id, label, v, set, min, max, step, hint }: { id: string; label: string; v: number[]; set: (x: number[]) => void; min: number; max: number; step: number; hint?: string }) {
  return (
    <Field label={`${label}: ${v[0]} – ${v[1]}`} hint={hint}>
      <div className="flex items-center gap-2">
        <input type="number" data-testid={`f-${id}-lo`} min={min} max={max} step={step} value={v[0]} onChange={(e) => set([Number(e.target.value), v[1]])} className="w-24" />
        <span className="text-slate-400">to</span>
        <input type="number" data-testid={`f-${id}-hi`} min={min} max={max} step={step} value={v[1]} onChange={(e) => set([v[0], Number(e.target.value)])} className="w-24" />
      </div>
    </Field>
  );
}

export default function DatasetBuild() {
  const [d, setD] = useState<Json>(null);
  const [sc, setSc] = useState<Json>(null);
  const [seed, setSeed] = useState(42);
  const [videos, setVideos] = useState<string[]>([]);
  const [sources, setSources] = useState<string[]>([]);
  const [real, setReal] = useState(false);
  const [rf, setRf] = useState(false);
  const [name, setName] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [previewId, setPreviewId] = useState<number | null>(null);
  const [buildId, setBuildId] = useState<number | null>(null);
  const { jobs } = useLive();
  const builds = useJobs(["dataset_build"]);
  useEffect(() => {
    api.get("/api/builds/defaults").then((x) => {
      setD(x); setSc(x.synthetic); setSeed(x.seed); setVideos(x.videos.map((v: Json) => v.name)); setSources(Object.keys(x.logo_sources));
    }).catch((e) => setErr(e.message));
  }, []);
  if (!d || !sc) return <div data-testid="page-build"><ErrorBox error={err} /></div>;
  const up = (k: string, v: Json) => setSc({ ...sc, [k]: v });
  const body = () => ({ name, synthetic: sc, seed, videos: videos.length === d.videos.length ? [] : videos,
    logo_sources: sources.length === Object.keys(d.logo_sources).length ? [] : sources, include_real: real, include_roboflow: rf });
  const preview = async () => { try { setErr(null); const j = await api.post("/api/builds/preview", body()); setPreviewId(j.id); } catch (e) { setErr((e as Error).message); } };
  const build = async () => { try { setErr(null); const j = await api.post("/api/builds", body()); setBuildId(j.id); } catch (e) { setErr((e as Error).message); } };
  const pj = previewId ? jobs[previewId] : null;
  const bj = buildId ? jobs[buildId] : builds.find(isActive) ?? null;
  const total = (sc.counts.train || 0) + (sc.counts.val || 0) + (sc.counts.test || 0);
  const toggle = (arr: string[], set: (x: string[]) => void, v: string) => set(arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);
  return (
    <div data-testid="page-build">
      <PageHeader title="Generate synthetic dataset" sub="Logos pasted onto real broadcast frames with random size, position, opacity and tint, plus text/graphic hard negatives. Same settings + seed = same images."
        actions={<Link to="/datasets"><Button>← Datasets</Button></Link>} />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card title="Counts & seed" testid="build-counts">
          <div className="grid grid-cols-3 gap-2">
            {(["train", "val", "test"] as const).map((s) => (
              <Field key={s} label={s}><input type="number" data-testid={`f-count-${s}`} min={0} max={50000} value={sc.counts[s] ?? 0} onChange={(e) => up("counts", { ...sc.counts, [s]: Number(e.target.value) })} /></Field>))}
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2">
            <Field label="Seed"><input type="number" data-testid="f-seed" value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></Field>
            <Field label="Output size (long side px)"><input type="number" data-testid="f-out_long_side" value={sc.out_long_side} onChange={(e) => up("out_long_side", Number(e.target.value))} /></Field>
          </div>
          <p className="mt-2 text-xs text-slate-500">{total.toLocaleString()} synthetic images in total.</p>
          <Slider id="positive_fraction" label="Images with a logo" v={sc.positive_fraction} set={(x) => up("positive_fraction", x)} min={0} max={1} step={0.01} hint="the rest are logo-free hard negatives" />
          <Slider id="negative_overlay_prob" label="Hard-negative overlay on logo images" v={sc.negative_overlay_prob} set={(x) => up("negative_overlay_prob", x)} min={0} max={1} step={0.01} hint={d.notes.hard_negative} />
          <Slider id="second_logo_prob" label="Second logo" v={sc.second_logo_prob} set={(x) => up("second_logo_prob", x)} min={0} max={1} step={0.01} />
        </Card>
        <Card title="Logo appearance" testid="build-appearance">
          <Range id="opacity" label="Opacity" v={sc.opacity} set={(x) => up("opacity", x)} min={0.05} max={1} step={0.05} />
          <Range id="logo_width_frac" label="Logo width (fraction of frame)" v={sc.logo_width_frac} set={(x) => up("logo_width_frac", x)} min={0.005} max={0.5} step={0.005} />
          <Slider id="corner_prob" label="Placed in a corner" v={sc.corner_prob} set={(x) => up("corner_prob", x)} min={0} max={1} step={0.01} hint="otherwise anywhere in the frame" />
          <Slider id="partial_out_prob" label="Partly outside the frame" v={sc.partial_out_prob} set={(x) => up("partial_out_prob", x)} min={0} max={1} step={0.01} />
          <Range id="jpeg_quality" label="JPEG quality" v={sc.jpeg_quality} set={(x) => up("jpeg_quality", x)} min={10} max={100} step={1} />
          <div className="mt-2 text-sm font-medium text-slate-600">Tint modes (relative weight, 0 = off)</div>
          <div className="mt-1 grid grid-cols-2 gap-2">
            {Object.keys(STYLE_HELP).map((k) => (
              <Field key={k} label={k} hint={STYLE_HELP[k]}><input type="number" data-testid={`f-style-${k}`} min={0} step={0.05} value={sc.styles?.[k] ?? 0} onChange={(e) => up("styles", { ...sc.styles, [k]: Number(e.target.value) })} /></Field>))}
          </div>
        </Card>
        <Card title="Sources" testid="build-sources">
          <div className="text-sm font-medium text-slate-600">Background videos (split-disjoint)</div>
          <div className="mt-1 space-y-1">
            {d.videos.map((v: Json) => (
              <label key={v.name} className="flex items-center gap-2 text-sm"><input type="checkbox" className="w-auto" data-testid={`video-${v.name}`} checked={videos.includes(v.name)} onChange={() => toggle(videos, setVideos, v.name)} />
                {v.name} <span className="text-xs text-slate-400">{v.split} · {v.frames} frames</span></label>))}
          </div>
          <div className="mt-3 text-sm font-medium text-slate-600">Logo sources</div>
          <div className="mt-1 space-y-1">
            {Object.entries(d.logo_sources as Record<string, Json>).map(([k, c]) => (
              <label key={k} className="flex items-center gap-2 text-sm"><input type="checkbox" className="w-auto" data-testid={`source-${k}`} checked={sources.includes(k)} onChange={() => toggle(sources, setSources, k)} />
                {k} <span className="text-xs text-slate-400">{c.train}/{c.val}/{c.test} logos</span></label>))}
          </div>
          <div className="mt-3 space-y-1">
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="w-auto" data-testid="f-include-real" checked={real} onChange={() => setReal(!real)} disabled={!d.real_available} />add real annotated clips (EP_07, mountaintop, artemis, voa)</label>
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="w-auto" data-testid="f-include-roboflow" checked={rf} onChange={() => setRf(!rf)} disabled={!d.roboflow_projects.length} />add Roboflow conversions ({d.roboflow_projects.join(", ") || "none"})</label>
          </div>
          <p className="mt-2 text-[11px] text-slate-400">Inputs are read-only from {d.inputs.frames.replace(/\/frames$/, "")}.</p>
        </Card>
      </div>
      <Card title="Preview" className="mt-4" testid="build-preview-card"
        actions={<Button data-testid="build-preview" disabled={!!pj && isActive(pj)} onClick={preview}>Preview 24 samples</Button>}>
        {pj ? (pj.status === "done" ? (
          <div>
            <p className="mb-2 text-xs text-slate-600" data-testid="preview-stats">{pj.result?.samples} samples, {pj.result?.positive} with logos · from {pj.result?.frames_available} frames and {pj.result?.logos_available} logos (train split). Green = logo box; label = tint mode + opacity.</p>
            <img data-testid="preview-sheet" src={`/api/builds/preview/${pj.id}/sheet.jpg`} className="w-full rounded-md border border-slate-200" alt="preview sheet" />
          </div>) : pj.status === "error" ? <ErrorBox error={pj.error} /> :
          <div className="text-sm text-slate-600">#{pj.id} <Badge status={pj.status} /> generating preview…</div>)
          : <Empty>Generate a contact sheet with the current settings before building (nothing is written to any dataset).</Empty>}
      </Card>
      <Card title="Build" className="mt-4" testid="build-card">
        <div className="flex items-end gap-3">
          <Field label="Dataset name" className="flex-1"><input data-testid="build-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. logo_watermark_v2" /></Field>
          <Button kind="primary" data-testid="build-start" disabled={!name || (!!bj && isActive(bj))} onClick={build}>Build dataset ({total.toLocaleString()} images)</Button>
        </div>
        {bj && (
          <div className="mt-3 rounded-md border border-slate-200 p-3 text-sm" data-testid="build-progress">
            <div className="flex items-center justify-between">
              <span>#{bj.id} {bj.title} · {bj.progress?.step ?? "queued"} {bj.progress?.total ? `${bj.progress.done}/${bj.progress.total}` : ""} {bj.progress?.split ? `(${bj.progress.split})` : ""}</span>
              <span className="flex items-center gap-2"><Badge status={bj.status} />{isActive(bj) && <Button kind="danger" className="!py-0.5" data-testid="build-cancel" onClick={() => api.post(`/api/jobs/${bj.id}/cancel`)}>Cancel</Button>}</span>
            </div>
            <Progress className="mt-1.5" value={bj.progress?.fraction} />
            {bj.status === "done" && <div className="mt-2 text-xs" data-testid="build-done">Registered as dataset #{bj.result?.dataset_id} · splits {Object.entries(bj.result?.splits ?? {}).map(([k, v]: [string, Json]) => `${k} ${v.images}`).join(", ")} · leakage violations {bj.result?.leakage_violations} · analytics job #{bj.result?.analyze_job}. <Link className="text-indigo-600 underline" to={`/datasets?id=${bj.result?.dataset_id}`}>Open dataset</Link></div>}
            {bj.status === "error" && <ErrorBox error={bj.error} />}
            {bj.status === "cancelled" && <div className="mt-2 text-xs text-slate-500">Cancelled; the partial output was removed.</div>}
          </div>)}
      </Card>
    </div>
  );
}
