import { useEffect, useMemo, useState } from "react";
import { api, isActive, type Dataset, type Json } from "../api";
import { useJobs, useLive } from "../live";
import { Badge, Bars, BoxedImage, Button, Empty, ErrorBox, Heatmap, Histogram, Progress } from "../ui";

const ISSUE_LABEL: Record<string, string> = {
  tiny_box: "Tiny boxes", out_of_bounds: "Out-of-bounds boxes", overlapping_boxes: "Overlapping boxes", duplicate_box: "Duplicate boxes",
  degenerate_box: "Zero-size boxes", wrong_class: "Wrong class id", invalid_row: "Unparsable label rows", missing_label_file: "Images without a label file", unreadable_image: "Unreadable images",
};

export function DatasetAnalytics({ ds }: { ds: Dataset }) {
  const [a, setA] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  const [split, setSplit] = useState("all");
  const [issueKind, setIssueKind] = useState<string | null>(null);
  const [crossOnly, setCrossOnly] = useState(true);
  const { version } = useLive();
  const job = useJobs(["dataset_analyze"]).find((j) => j.params?.dataset_id === ds.id && isActive(j));
  const summary = ds.stats?.analytics;
  useEffect(() => {
    if (!summary) { setA(null); return; }
    api.get(`/api/datasets/${ds.id}/analytics`).then((d) => { setA(d); setErr(null); }).catch((e) => setErr(e.message));
  }, [ds.id, summary?.analyzed, version]);
  const run = () => api.post(`/api/datasets/${ds.id}/analyze`, {}).catch((e) => setErr(e.message));
  const splits = a ? Object.keys(a.splits) : [];
  const bx = a?.boxes?.[split];
  const issues = useMemo(() => Object.entries(a?.issues?.counts ?? {}).sort((x, y) => (y[1] as number) - (x[1] as number)) as [string, number][], [a]);
  const kind = issueKind ?? issues[0]?.[0] ?? null;
  const clusters = (a?.duplicates?.list ?? []).filter((c: Json) => !crossOnly || c.cross_split);
  const img = (s: string, n: string) => `/api/datasets/${ds.id}/image/${s}/${encodeURIComponent(n)}`;
  const se: number[] = a?.bins?.size_edges ?? [];
  return (
    <div className="space-y-4 text-sm" data-testid="analytics">
      <div className="flex flex-wrap items-center gap-2">
        <Button kind="primary" data-testid="analyze" disabled={!!job} onClick={run}>{job ? "Analyzing…" : a ? "Re-run analysis" : "Run analysis"}</Button>
        {a && <span className="text-xs text-slate-500">analyzed {a.analyzed} · {a.images.toLocaleString()} images in {a.seconds}s · runs on the CPU worker</span>}
        {a && <span className="ml-auto"><Badge status={a.leakage.ok ? "done" : "error"} label={a.leakage.ok ? "No cross-split leakage" : "Cross-split leakage found"} /></span>}
      </div>
      {job && <div><div className="mb-1 text-xs text-slate-500">#{job.id} {job.progress?.stage ?? job.status} {job.progress?.total ? `${job.progress.done}/${job.progress.total}` : ""}</div><Progress value={job.progress?.fraction} /></div>}
      <ErrorBox error={err} onClose={() => setErr(null)} />
      {!a && !job && <Empty>No analytics yet. <b>Run analysis</b> scans every image and label: box geometry, sources, annotation issues, near-duplicate clusters and train/val/test leakage.</Empty>}
      {a && <>
        <div className="overflow-x-auto"><table data-testid="split-table">
          <thead><tr><th>Split</th><th>Images</th><th>With boxes</th><th>No labels (negatives)</th><th>Missing .txt</th><th>Empty .txt</th><th>Boxes</th><th>Boxes / image (0·1·2·3·4·5+)</th><th>Classes</th></tr></thead>
          <tbody>{splits.map((s) => { const x = a.splits[s]; return (
            <tr key={s}><td className="font-medium">{s}</td><td>{x.images.toLocaleString()}</td><td>{x.labeled.toLocaleString()}</td><td>{x.negatives.toLocaleString()} <span className="text-xs text-slate-400">({((x.negatives / Math.max(1, x.images)) * 100).toFixed(0)}%)</span></td><td>{x.missing_label_file}</td><td>{x.empty_label_file}</td><td>{x.boxes.toLocaleString()}</td>
              <td className="text-xs">{["0", "1", "2", "3", "4", "5+"].map((k) => x.boxes_per_image[k] ?? 0).join(" · ")}</td>
              <td className="text-xs">{Object.entries(a.classes[s] ?? {}).map(([c, n]) => `${a.names?.[c] ?? c}: ${n}`).join(", ") || "—"}</td></tr>); })}</tbody>
        </table></div>
        <div className="flex items-center gap-2"><span className="text-xs font-semibold text-slate-600">Box geometry for</span>
          <select data-testid="geom-split" value={split} onChange={(e) => setSplit(e.target.value)}>{["all", ...splits].map((s) => <option key={s}>{s}</option>)}</select>
          <span className="text-xs text-slate-500">{bx?.count.toLocaleString()} boxes · width px p5/p50/p95 {bx?.width_px?.p5}/{bx?.width_px?.p50}/{bx?.width_px?.p95} · height px {bx?.height_px?.p5}/{bx?.height_px?.p50}/{bx?.height_px?.p95}</span></div>
        {bx && <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 2xl:grid-cols-4">
          <Heatmap testid="heat-position" label="Box centre positions (image frame)" grid={bx.center_grid} cell={11} xLabels={["left", "right"]} yLabels={["top", "bottom"]} />
          <Heatmap testid="heat-size" label="Box size: height (rows, top = small) × width (cols)" grid={bx.wh_grid} cell={10} xLabels={[`w ${se[0]}`, `${se[se.length - 1]}`]} yLabels={[`h ${se[0]}`, `${se[se.length - 1]}`]} />
          <Histogram label="Aspect ratio (width / height, log scale)" counts={bx.aspect_hist} edges={a.bins.aspect_edges_log2} fmt={(x) => (2 ** x >= 1 ? `${(2 ** x).toFixed(0)}:1` : `1:${(2 ** -x).toFixed(0)}`)} />
          <Histogram label="Box area (share of image, log scale)" counts={bx.area_hist} edges={a.bins.area_edges_log10} fmt={(x) => `${(10 ** x * 100).toPrecision(1)}%`} />
        </div>}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div><div className="mb-1 text-xs font-semibold text-slate-600">Sources ({a.sources.by})</div>
            {splits.map((s) => <div key={s} className="mb-2"><div className="text-[11px] text-slate-500">{s}</div><Bars data={Object.entries(a.sources.counts[s] ?? {}).slice(0, 10) as [string, number][]} /></div>)}</div>
          {Object.keys(a.sources.styles ?? {}).length > 0 && <div><div className="mb-1 text-xs font-semibold text-slate-600">Synthetic logo styles</div>
            {Object.entries(a.sources.styles).map(([s, c]: [string, Json]) => <div key={s} className="mb-2"><div className="text-[11px] text-slate-500">{s}</div><Bars color="#10b981" data={Object.entries(c).slice(0, 8) as [string, number][]} /></div>)}</div>}
        </div>
        <div data-testid="issues">
          <div className="mb-1 text-xs font-semibold text-slate-600">Annotation issues <span className="font-normal text-slate-400">tiny = side &lt; {a.thresholds.tiny_px}px or area &lt; {a.thresholds.tiny_area * 100}% · overlap IoU ≥ {a.thresholds.overlap_iou} · duplicate IoU ≥ {a.thresholds.duplicate_box_iou}</span></div>
          {issues.length ? <>
            <div className="mb-2 flex flex-wrap gap-1">{issues.map(([k, n]) => (
              <button key={k} data-testid={`issue-${k}`} onClick={() => setIssueKind(k)} className={`rounded-full px-2 py-0.5 text-xs ${kind === k ? "bg-red-600 text-white" : "bg-red-50 text-red-700"}`}>{ISSUE_LABEL[k] ?? k}: {n.toLocaleString()}</button>))}</div>
            {kind && <div className="grid grid-cols-3 gap-2 md:grid-cols-6 xl:grid-cols-8">{(a.issues.examples[kind] ?? []).slice(0, 24).map((x: Json, i: number) => (
              <BoxedImage key={i} src={img(x.split, x.image)} boxes={x.boxes} color="border-red-500" caption={<span title={x.detail}>{x.split}/{x.image} · {x.detail}</span>} />))}</div>}
          </> : <Badge status="done" label="No annotation issues" />}
        </div>
        <div data-testid="near-dups">
          <div className="mb-1 flex flex-wrap items-center gap-3 text-xs"><span className="font-semibold text-slate-600">Near-duplicate clusters</span>
            <span className="text-slate-500">{a.duplicates.clusters.toLocaleString()} clusters ({a.duplicates.images_in_clusters.toLocaleString()} images; dHash distance ≤ {a.thresholds.near_duplicate_bits} bits) · {a.duplicates.exact_groups} exact-copy groups · {a.duplicates.cross_split_clusters} span splits</span>
            <label className="ml-auto flex items-center gap-1"><input type="checkbox" checked={crossOnly} onChange={(e) => setCrossOnly(e.target.checked)} />cross-split only</label></div>
          <div className="mb-2 text-xs">Leakage: {Object.keys(a.leakage.clusters_by_pair).length ? Object.entries(a.leakage.clusters_by_pair).map(([p, n]) => <span key={p} className="mr-2 rounded bg-amber-50 px-1.5 py-0.5 text-amber-800">{p}: {String(n)} clusters{a.leakage.exact_by_pair[p] ? ` (${a.leakage.exact_by_pair[p]} exact)` : ""}</span>) : <span className="text-emerald-700">none: no near-identical image appears in two splits</span>}</div>
          <div className="max-h-[28rem] space-y-2 overflow-auto">{clusters.slice(0, 40).map((c: Json, i: number) => (
            <div key={i} className="rounded-md border border-slate-200 p-2">
              <div className="mb-1 text-xs text-slate-600">{c.size} images · {Object.entries(c.splits).map(([s, n]) => `${s} ${n}`).join(", ")} {c.cross_split && <Badge status="error" label="cross-split" />}</div>
              <div className="grid grid-cols-4 gap-1 md:grid-cols-8">{c.members.map((m: Json) => <BoxedImage key={m.split + m.image} src={img(m.split, m.image)} caption={`${m.split}/${m.image}`} />)}</div>
            </div>))}
            {!clusters.length && <Empty>{crossOnly ? "No clusters span two splits." : "No near-duplicates."}</Empty>}
          </div>
        </div>
      </>}
    </div>
  );
}
