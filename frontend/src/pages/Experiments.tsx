import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, fmtTime, isActive, type Json } from "../api";
import { useJobs, useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, GpuWait, JobLog, LineChart, PageHeader, PALETTE, Progress } from "../ui";

const CURVES: [string, string, [number, number] | null][] = [
  ["metrics/mAP50(B)", "Val mAP50", [0, 1]], ["metrics/mAP50-95(B)", "Val mAP50-95", [0, 1]], ["metrics/precision(B)", "Val precision", [0, 1]],
  ["metrics/recall(B)", "Val recall", [0, 1]], ["train/box_loss", "Train box loss", null], ["val/box_loss", "Val box loss", null],
  ["train/cls_loss", "Train cls loss", null], ["val/cls_loss", "Val cls loss", null],
];
const f3 = (v: Json) => (v == null ? "—" : Number(v).toFixed(3));
const show = (v: Json) => (v == null ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v));

export default function Experiments() {
  const [params, setParams] = useSearchParams();
  const [runs, setRuns] = useState<Json[]>([]);
  const [sel, setSel] = useState<string[]>(() => (params.get("ids") ?? "").split(",").filter(Boolean));
  const [cmp, setCmp] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  const [allCfg, setAllCfg] = useState(false);
  const { version } = useLive();
  const fpJobs = useJobs(["compare"]);
  useEffect(() => { api.get("/api/experiments").then(setRuns).catch((e) => setErr(e.message)); }, [version]);
  const compare = async (ids = sel) => {
    setErr(null);
    try { setCmp(await api.get(`/api/experiments/compare?ids=${ids.map(encodeURIComponent).join(",")}`)); setParams({ ids: ids.join(",") }); } catch (e) { setErr((e as Error).message); }
  };
  useEffect(() => { if (sel.length >= 2 && !cmp) compare(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const lastFp = fpJobs[0];
  useEffect(() => { if (lastFp?.status === "done" && cmp) compare(cmp.runs.map((r: Json) => r.id)); }, [lastFp?.status]); // eslint-disable-line react-hooks/exhaustive-deps
  const toggle = (id: string, on: boolean) => setSel((s) => (on ? [...s, id] : s.filter((x) => x !== id)));
  const color = (i: number) => PALETTE[i % PALETTE.length];
  const measure = () => api.post("/api/experiments/compare-fp", { run_ids: cmp.runs.map((r: Json) => r.id) }).catch((e) => setErr(e.message));
  const confs = useMemo(() => { const s = new Set<string>(); for (const r of cmp?.runs ?? []) for (const c of Object.keys(r.fp_by_video?.fp_by_video ?? {})) s.add(c); return [...s].sort(); }, [cmp]);
  const videos = useMemo(() => { const s = new Set<string>(); for (const r of cmp?.runs ?? []) for (const t of Object.values(r.fp_by_video?.fp_by_video ?? {}) as Json[]) for (const v of Object.keys(t)) s.add(v); return [...s].sort(); }, [cmp]);
  return (
    <div data-testid="page-experiments">
      <PageHeader title="Experiments" sub="Compare training runs: overlaid curves, config differences, test-set metrics and false positives per background video." />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <Card title="Runs" testid="runs" actions={<Button kind="primary" data-testid="compare" disabled={sel.length < 2} onClick={() => compare()}>Compare {sel.length || ""} selected</Button>}>
        {runs.length ? <table>
          <thead><tr><th /><th>Run</th><th>Source</th><th>Status</th><th>Epochs</th><th>Best val mAP50</th><th>Best mAP50-95</th><th>Base · imgsz</th><th>Test eval</th><th>Model</th><th>Updated</th></tr></thead>
          <tbody>{runs.map((r) => (
            <tr key={r.id} data-testid={`run-${r.name}`}>
              <td><input type="checkbox" data-testid={`pick-${r.name}`} checked={sel.includes(r.id)} onChange={(e) => toggle(r.id, e.target.checked)} /></td>
              <td className="font-medium">{r.name}</td><td className="text-xs text-slate-500">{r.kind === "studio" ? "Studio" : "runs/"}</td>
              <td><Badge status={r.status === "incomplete" ? "interrupted" : r.status} label={r.status} /></td>
              <td>{r.epochs}{r.epochs_planned ? ` / ${r.epochs_planned}` : ""}</td><td>{f3(r.best?.["metrics/mAP50(B)"])}</td><td>{f3(r.best?.["metrics/mAP50-95(B)"])}</td>
              <td className="text-xs">{r.base ?? "—"} · {r.imgsz ?? "—"}</td><td>{r.has_eval ? "yes" : "—"}</td>
              <td className="text-xs">{r.model ? <Link className="text-indigo-600 hover:underline" to={`/models?id=${r.model.id}`}>v{r.model.version} {r.model.name}</Link> : "—"}</td>
              <td className="text-xs text-slate-500">{fmtTime(r.created)}</td>
            </tr>))}</tbody>
        </table> : <Empty>No runs with results.csv yet.</Empty>}
      </Card>
      {cmp && <>
        <Card title="Curves" className="mt-4" testid="curves">
          <div className="mb-2 flex flex-wrap gap-3 text-xs">{cmp.runs.map((r: Json, i: number) => <span key={r.id} className="inline-flex items-center gap-1"><span className="inline-block h-2 w-4 rounded" style={{ background: color(i) }} />{r.name}</span>)}</div>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 2xl:grid-cols-4">{CURVES.map(([k, label, range]) => (
            <div key={k}><div className="mb-1 text-xs font-semibold text-slate-600">{label}</div>
              <LineChart height={150} xLabel="epoch" yMin={range?.[0]} yMax={range?.[1]} series={cmp.runs.map((r: Json, i: number) => ({ name: r.name, color: color(i), points: r.curves[k] ?? [] }))} /></div>))}</div>
        </Card>
        <Card title="Test-set metrics (best checkpoint, scripts/train_mvp.py eval)" className="mt-4" testid="eval-table">
          {cmp.eval_table.length ? <div className="overflow-x-auto"><table>
            <thead><tr><th>Eval set</th>{cmp.runs.map((r: Json, i: number) => <th key={r.id} style={{ color: color(i) }}>{r.name}</th>)}</tr></thead>
            <tbody>{cmp.eval_table.map((row: Json) => {
              const best = Math.max(...row.values.map((v: Json) => v?.mAP50 ?? -1));
              return <tr key={row.set}><td className="font-medium">{row.set}</td>{row.values.map((v: Json, i: number) => (
                <td key={i} className={`text-xs ${v && v.mAP50 === best ? "bg-emerald-50 font-semibold" : ""}`}>{v ? <>mAP50 {f3(v.mAP50)} · 50-95 {f3(v.mAP50_95)}<br />P {f3(v.precision)} · R {f3(v.recall)} · {v.images} imgs<br />@0.25 tp/fp/fn {v.tp}/{v.fp}/{v.fn}{v.fp_image_rate != null ? ` · FP-img ${f3(v.fp_image_rate)}` : ""}</> : <span className="text-slate-400">not evaluated</span>}</td>))}</tr>;
            })}</tbody></table></div> : <Empty>None of these runs has eval.json (Studio runs get it when training finishes; use Evaluate on the Models page).</Empty>}
          {cmp.runs.some((r: Json) => r.studio_evals?.length) && <div className="mt-3 text-xs text-slate-600">Studio evaluations: {cmp.runs.map((r: Json) => (r.studio_evals ?? []).map((e: Json) => <span key={r.id + e.job_id} className="mr-2 rounded bg-slate-100 px-1.5 py-0.5">{r.name} #{e.job_id} on {e.datasets.join("+")}: {Object.entries(e.eval ?? {}).map(([k, v]: [string, Json]) => `${k} mAP50 ${f3(v.mAP50)}`).join(", ")}</span>))}</div>}
        </Card>
        <Card title="False positives per background video (logo-free synthetic test images)" className="mt-4" testid="fp-table"
          actions={<Button data-testid="measure-fp" disabled={isActive(lastFp) || cmp.runs.some((r: Json) => !r.has_weights)} onClick={measure}>{isActive(lastFp) ? "Measuring…" : "Measure on GPU"}</Button>}>
          {lastFp && isActive(lastFp) && <div className="mb-3"><div className="mb-1 text-xs text-slate-500">#{lastFp.id} {lastFp.title}</div><Progress value={lastFp.status === "running" ? 0.5 : 0.05} /><GpuWait job={lastFp} /><div className="mt-2"><JobLog job={lastFp} lines={15} /></div></div>}
          {lastFp?.status === "error" && <ErrorBox error={`#${lastFp.id} failed: ${lastFp.error}`} />}
          {confs.length ? <div className="overflow-x-auto"><table>
            <thead><tr><th>Video</th><th>conf</th>{cmp.runs.map((r: Json, i: number) => <th key={r.id} style={{ color: color(i) }}>{r.name}</th>)}</tr></thead>
            <tbody>{videos.flatMap((v) => confs.map((c) => (
              <tr key={v + c}><td className="font-medium">{v}</td><td>{c}</td>{cmp.runs.map((r: Json) => { const x = r.fp_by_video?.fp_by_video?.[c]?.[v]; return <td key={r.id} className="text-xs">{x ? `${x[0]} / ${x[1]} images (${((x[0] / Math.max(1, x[1])) * 100).toFixed(0)}%)` : "—"}</td>; })}</tr>)))}</tbody>
          </table><div className="mt-1 text-[11px] text-slate-400">Measured with scripts/compare_checkpoints.py · {cmp.runs.map((r: Json) => r.fp_by_video ? `${r.name}: ${fmtTime(r.fp_by_video.measured)}` : `${r.name}: not measured`).join(" · ")}</div></div>
            : <Empty>Not measured yet. <b>Measure on GPU</b> runs scripts/compare_checkpoints.py on the training worker (waits for the GPU like any training job).</Empty>}
        </Card>
        <Card title={`Config differences (${cmp.config_diff.length})`} className="mt-4" testid="config-diff" actions={<label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={allCfg} onChange={(e) => setAllCfg(e.target.checked)} />show identical settings ({cmp.config_same.length})</label>}>
          <div className="overflow-x-auto"><table>
            <thead><tr><th>Setting</th>{cmp.runs.map((r: Json, i: number) => <th key={r.id} style={{ color: color(i) }}>{r.name}</th>)}</tr></thead>
            <tbody>{[...cmp.config_diff.map((d: Json) => ({ ...d, diff: true })), ...(allCfg ? cmp.config_same : [])].map((d: Json) => (
              <tr key={d.key} className={d.diff ? "bg-amber-50/50" : ""}><td className="font-mono text-xs">{d.key}</td>{d.values.map((v: Json, i: number) => <td key={i} className="max-w-xs break-all font-mono text-xs">{show(v)}</td>)}</tr>))}</tbody>
          </table></div>
        </Card>
      </>}
    </div>
  );
}
