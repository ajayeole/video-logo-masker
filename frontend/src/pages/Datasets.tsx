import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, fmtTime, isActive, type Dataset, type Job, type Json } from "../api";
import { useJobs, useLive } from "../live";
import { PathPicker, type PickMode } from "../PathPicker";
import { Badge, Button, Card, Empty, ErrorBox, Field, Modal, PageHeader, Progress, Tabs } from "../ui";
import { DatasetAnalytics } from "./DatasetAnalytics";

const counts = (d: Dataset) => (d.stats?.counts ?? {}) as Record<string, { images: number }>;

function ImportDialog({ open, onClose, onQueued }: { open: boolean; onClose: () => void; onQueued: (j: Job) => void }) {
  const [tab, setTab] = useState<"folder" | "zip" | "roboflow">("folder");
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const [valFrac, setValFrac] = useState(0.1);
  const [insp, setInsp] = useState<Json>(null);
  const [keep, setKeep] = useState<number[] | null>(null);
  const [rf, setRf] = useState({ workspace: "", project: "", version: "" });
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [pick, setPick] = useState<PickMode | null>(null);
  const [cfg, setCfg] = useState<Json>(null);
  useEffect(() => { if (open) api.get("/api/config").then(setCfg).catch(() => {}); }, [open]);
  useEffect(() => { setInsp(null); setKeep(null); setErr(null); }, [tab, path]);
  const inspect = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api.post("/api/datasets/inspect", { path });
      setInsp(r);
      setKeep(r.classes ? r.classes.map((c: Json) => c.id) : null);
      if (!name) setName(path.split("/").filter(Boolean).pop() ?? "");
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      let body: Json = { source: tab, name, val_frac: valFrac };
      if (tab === "folder") body = { ...body, path, keep_classes: keep && insp?.classes && keep.length < insp.classes.length ? keep : null };
      if (tab === "zip") {
        let p = path;
        if (file) { const up = await api.upload("/api/datasets/upload", file); p = up.path; body.delete_upload = true; }
        body = { ...body, path: p };
      }
      if (tab === "roboflow") body = { ...body, workspace: rf.workspace, project: rf.project, version: rf.version ? Number(rf.version) : null };
      const j = await api.post<Job>("/api/datasets/import", body);
      onQueued(j); onClose();
      setPath(""); setName(""); setFile(null); setInsp(null);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <Modal open={open} title="Import dataset" onClose={onClose} wide>
      <Tabs value={tab} onChange={setTab} tabs={[["folder", "Local folder"], ["zip", "ZIP archive"], ["roboflow", "Roboflow"]]} />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <p className="mb-3 text-xs text-slate-500">YOLO-format datasets (Roboflow export, Ultralytics images/ + labels/, or a flat images/ + labels/ folder). The source is never modified: a converted single-class copy (class 0 = logo_watermark) is written to the Studio data folder; polygons become boxes; a deterministic val split is created if the source has none.</p>
      {tab !== "roboflow" && (
        <div className="mb-3 flex items-end gap-2">
          <Field label={tab === "folder" ? "Folder on this machine" : "ZIP path on this machine"} className="flex-1">
            <input data-testid="import-path" value={path} onChange={(e) => setPath(e.target.value)} placeholder="/path/to/dataset" className="font-mono text-xs" />
          </Field>
          <Button onClick={() => setPick(tab === "folder" ? "dataset" : "zip")}>Browse…</Button>
          {tab === "folder" && <Button data-testid="inspect" onClick={inspect} disabled={!path || busy}>Inspect</Button>}
        </div>
      )}
      {tab === "zip" && (
        <Field label="…or upload a ZIP from this browser" className="mb-3">
          <input type="file" accept=".zip" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </Field>
      )}
      {tab === "roboflow" && (
        <div className="mb-3 grid grid-cols-3 gap-3">
          <Field label="Workspace"><input value={rf.workspace} onChange={(e) => setRf({ ...rf, workspace: e.target.value })} placeholder="hager7n1" /></Field>
          <Field label="Project"><input value={rf.project} onChange={(e) => setRf({ ...rf, project: e.target.value })} placeholder="channel-logo-detection" /></Field>
          <Field label="Version" hint="empty = latest"><input type="number" min={1} value={rf.version} onChange={(e) => setRf({ ...rf, version: e.target.value })} /></Field>
          <div className={`col-span-3 rounded-md px-3 py-2 text-xs ${cfg?.roboflow_key_set ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-800"}`}>
            {cfg?.roboflow_key_set ? "ROBOFLOW_API_KEY is set in the Studio environment (read from env, never stored by the Studio)." : "ROBOFLOW_API_KEY is not set. Export it before starting scripts/studio.sh."}
          </div>
        </div>
      )}
      {insp && (
        <div className="mb-3 rounded-md border border-slate-200 p-3 text-sm" data-testid="inspect-result">
          <div className="mb-2 text-xs text-slate-500">Layout <b>{insp.layout}</b> · root <span className="font-mono">{insp.root}</span></div>
          <div className="mb-2 flex flex-wrap gap-3">{Object.entries(insp.splits).map(([s, v]: [string, Json]) => <span key={s} className="rounded bg-slate-100 px-2 py-0.5 text-xs">{s}: {v.images} images, {v.label_files} labels</span>)}</div>
          <div className="text-xs font-medium text-slate-600">Original classes → logo_watermark (uncheck classes that are not logos/watermarks)</div>
          <div className="mt-1 grid max-h-40 grid-cols-2 gap-1 overflow-auto md:grid-cols-3">
            {insp.classes.map((c: Json) => (
              <label key={c.id} className="flex items-center gap-2 text-xs">
                <input type="checkbox" checked={keep?.includes(c.id) ?? true} onChange={(e) => setKeep((k) => (e.target.checked ? [...(k ?? []), c.id] : (k ?? []).filter((x) => x !== c.id)))} />
                {c.id}: {c.name} <span className="text-slate-400">({c.boxes_sampled} boxes sampled)</span>
              </label>
            ))}
            {!insp.classes.length && <span className="text-xs text-slate-400">no labels found (negative-only dataset)</span>}
          </div>
        </div>
      )}
      <div className="flex items-end gap-3">
        <Field label="Dataset name" className="flex-1"><input data-testid="import-name" value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="Val fraction" hint="used only if no val split"><input type="number" step={0.05} min={0} max={0.5} value={valFrac} onChange={(e) => setValFrac(Number(e.target.value))} className="w-24" /></Field>
        <Button kind="primary" data-testid="import-submit" disabled={busy || !name || (tab === "folder" && !insp) || (tab === "zip" && !path && !file) || (tab === "roboflow" && !(rf.workspace && rf.project))} onClick={submit}>Import</Button>
      </div>
      <PathPicker open={!!pick} mode={pick ?? "folder"} onClose={() => setPick(null)} onPick={(p) => setPath(p[0])} />
    </Modal>
  );
}

function Gallery({ ds }: { ds: Dataset }) {
  const splits = ds.splits ?? Object.keys(counts(ds));
  const [split, setSplit] = useState(splits.includes("train") ? "train" : splits[0]);
  const [which, setWhich] = useState("all");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<Json>(null);
  const [err, setErr] = useState<string | null>(null);
  const limit = 24;
  useEffect(() => { setOffset(0); }, [split, which, ds.id]);
  useEffect(() => {
    if (!split) return;
    api.get(`/api/datasets/${ds.id}/samples?split=${split}&which=${which}&offset=${offset}&limit=${limit}`).then((d) => { setData(d); setErr(null); }).catch((e) => setErr(e.message));
  }, [ds.id, split, which, offset]);
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <select value={split} onChange={(e) => setSplit(e.target.value)}>{splits.map((s) => <option key={s}>{s}</option>)}</select>
        <select value={which} onChange={(e) => setWhich(e.target.value)}><option value="all">all images</option><option value="positive">with logos</option><option value="negative">no logo (negatives)</option></select>
        <span className="text-xs text-slate-500">{data ? `${data.total.toLocaleString()} images in split` : ""}</span>
        <div className="ml-auto flex gap-1">
          <Button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}>‹ Prev</Button>
          <Button disabled={!data || data.items.length < limit} onClick={() => setOffset(offset + limit)}>Next ›</Button>
        </div>
      </div>
      <ErrorBox error={err} />
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-6" data-testid="gallery">
        {data?.items.map((it: Json) => (
          <figure key={it.name} className="overflow-hidden rounded-md border border-slate-200 bg-slate-100">
            <div className="relative">
              <img src={`/api/datasets/${ds.id}/image/${split}/${encodeURIComponent(it.name)}`} className="block w-full" loading="lazy" alt={it.name} />
              {it.boxes.map((b: number[], i: number) => (
                <div key={i} className="absolute border-2 border-fuchsia-500" style={{ left: `${(b[1] - b[3] / 2) * 100}%`, top: `${(b[2] - b[4] / 2) * 100}%`, width: `${b[3] * 100}%`, height: `${b[4] * 100}%` }} />
              ))}
            </div>
            <figcaption className="truncate px-1.5 py-1 text-[10px] text-slate-500">{it.boxes.length} box{it.boxes.length === 1 ? "" : "es"} · {it.name}</figcaption>
          </figure>
        ))}
      </div>
      {data && !data.items.length && <Empty>No images match this filter.</Empty>}
    </div>
  );
}

function Validation({ v }: { v: Json }) {
  if (!v) return <Empty>Not validated yet. Run <b>Validate</b> to check annotations and find duplicates.</Empty>;
  const t = v.totals ?? {};
  const dup = v.duplicates ?? {};
  return (
    <div className="space-y-3 text-sm" data-testid="validation">
      <div className="flex flex-wrap items-center gap-2">
        <Badge status={v.ok ? "done" : "error"} label={v.ok ? "Annotations valid" : "Problems found"} />
        <span className="text-xs text-slate-500">validated {v.validated}</span>
      </div>
      <table>
        <thead><tr><th>Split</th><th>Images</th><th>Boxes</th><th>Negatives</th><th>Missing labels</th><th>Invalid rows</th><th>Wrong class</th><th>Out of range</th><th>Unreadable</th></tr></thead>
        <tbody>
          {Object.entries(v.splits).map(([s, x]: [string, Json]) => (
            <tr key={s}><td className="font-medium">{s}</td><td>{x.images}</td><td>{x.boxes}</td><td>{x.negatives}</td><td>{x.missing_labels}</td><td>{x.invalid_rows}</td><td>{x.wrong_class}</td><td>{x.out_of_range}</td><td>{x.unreadable}</td></tr>
          ))}
          <tr className="font-semibold"><td>total</td><td>{t.images}</td><td>{t.boxes}</td><td>{t.negatives}</td><td>{t.missing_labels}</td><td>{t.invalid_rows}</td><td>{t.wrong_class}</td><td>{t.out_of_range}</td><td>{t.unreadable}</td></tr>
        </tbody>
      </table>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div className="rounded-md bg-slate-50 p-2 text-xs">Exact duplicates<div className="text-lg font-semibold">{dup.exact}</div>{dup.exact_cross_split} across splits</div>
        <div className="rounded-md bg-slate-50 p-2 text-xs">Perceptual duplicates<div className="text-lg font-semibold">{dup.perceptual}</div>{dup.perceptual_cross_split} across splits</div>
        <div className="col-span-2 rounded-md bg-slate-50 p-2 text-xs">Box sizes (share of image area)<div className="mt-1 flex flex-wrap gap-2">{Object.entries(v.box_sizes ?? {}).map(([k, n]) => <span key={k} className="rounded bg-white px-1.5 py-0.5">{k}: {String(n)}</span>)}</div></div>
      </div>
      {(dup.exact_cross_split > 0 || dup.perceptual_cross_split > 0) && <div className="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800">Cross-split duplicates mean train/test leakage: the same image appears in more than one split.</div>}
      {!!v.issues?.length && (
        <details><summary className="cursor-pointer text-xs text-slate-600">{v.issues.length}{v.issues_truncated ? "+" : ""} issues</summary>
          <table className="mt-2"><tbody>{v.issues.slice(0, 100).map((i: Json, k: number) => <tr key={k}><td>{i.kind}</td><td>{i.split}</td><td className="font-mono text-xs">{i.image}</td><td className="text-xs">{i.detail}</td></tr>)}</tbody></table>
        </details>
      )}
      {!!dup.examples?.length && (
        <details><summary className="cursor-pointer text-xs text-slate-600">Duplicate examples</summary>
          <table className="mt-2"><tbody>{dup.examples.map((x: Json, k: number) => <tr key={k}><td>{x.type}</td><td className="font-mono text-xs">{x.a}</td><td className="font-mono text-xs">{x.b}</td><td>{x.cross_split ? "cross-split" : ""}</td></tr>)}</tbody></table>
        </details>
      )}
    </div>
  );
}

export default function Datasets() {
  const [rows, setRows] = useState<Dataset[]>([]);
  const [selId, setSelId] = useState<number | null>(() => { const v = new URLSearchParams(location.search).get("id"); return v ? Number(v) : null; });
  const [sel, setSel] = useState<Dataset | null>(null);
  const [checked, setChecked] = useState<number[]>([]);
  const [importOpen, setImportOpen] = useState(false);
  const [tab, setTab] = useState<"quality" | "analytics" | "preview">("analytics");
  const [err, setErr] = useState<string | null>(null);
  const { version } = useLive();
  const dsJobs = useJobs(["dataset_import", "dataset_validate", "dataset_analyze", "dataset_build"]);
  const nav = useNavigate();
  const load = () => api.get<Dataset[]>("/api/datasets").then((r) => { setRows(r); setErr(null); }).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [version]);
  useEffect(() => {
    if (selId == null) { setSel(null); return; }
    api.get<Dataset>(`/api/datasets/${selId}`).then(setSel).catch((e) => setErr(e.message));
  }, [selId, version]);
  const activeDsJobs = dsJobs.filter(isActive);
  const validating = useMemo(() => dsJobs.find((j) => j.kind === "dataset_validate" && isActive(j) && j.params?.dataset_id === selId), [dsJobs, selId]);
  const validate = async () => { try { await api.post(`/api/datasets/${selId}/validate`); } catch (e) { setErr((e as Error).message); } };
  return (
    <div data-testid="page-datasets">
      <PageHeader title="Datasets" sub="YOLO datasets available for training. Linked datasets are read in place; imported ones are converted copies."
        actions={<>
          <Button disabled={!checked.length} data-testid="train-selected" onClick={() => nav(`/training?datasets=${checked.join(",")}`)}>Train with {checked.length || ""} selected</Button>
          <Button data-testid="open-build" onClick={() => nav("/datasets/build")}>✦ Generate synthetic</Button>
          <Button kind="primary" data-testid="open-import" onClick={() => setImportOpen(true)}>+ Import dataset</Button>
        </>} />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      {activeDsJobs.map((j) => (
        <div key={j.id} className="mb-3 rounded-md border border-blue-100 bg-blue-50 px-3 py-2 text-sm" data-testid="dataset-job">
          <div className="flex items-center justify-between"><span>#{j.id} {j.title} · {j.progress?.stage ?? "queued"} {j.progress?.total ? `${j.progress.done}/${j.progress.total}` : ""}</span>
            <div className="flex items-center gap-2"><Badge status={j.status} /><Button kind="danger" className="!py-0.5" onClick={() => api.post(`/api/jobs/${j.id}/cancel`)}>Cancel</Button></div></div>
          <Progress className="mt-1.5" value={j.progress?.fraction} />
        </div>
      ))}
      {dsJobs.filter((j) => j.status === "error").slice(0, 2).map((j) => <ErrorBox key={j.id} error={`#${j.id} ${j.title} failed: ${j.error}`} />)}
      <Card>
        {rows.length ? (
          <table data-testid="dataset-table">
            <thead><tr><th /><th>Name</th><th>Type</th><th>Status</th><th>Splits (images)</th><th>Validation</th><th>Added</th></tr></thead>
            <tbody>
              {rows.map((d) => (
                <tr key={d.id} className={`cursor-pointer hover:bg-slate-50 ${selId === d.id ? "bg-indigo-50/60" : ""}`} onClick={() => setSelId(d.id)}>
                  <td onClick={(e) => e.stopPropagation()}><input type="checkbox" disabled={d.status !== "ready"} checked={checked.includes(d.id)} onChange={(e) => setChecked((c) => (e.target.checked ? [...c, d.id] : c.filter((x) => x !== d.id)))} /></td>
                  <td className="font-medium">{d.name}</td>
                  <td><span className="text-xs text-slate-500">{d.kind === "linked" ? "linked (read-only)" : `imported · ${d.source?.type}`}</span></td>
                  <td><Badge status={d.status} /></td>
                  <td className="text-xs">{Object.entries(counts(d)).map(([s, v]) => `${s} ${v.images.toLocaleString()}`).join(" · ")}</td>
                  <td>{d.stats?.validation ? <Badge status={d.stats.validation.ok ? "done" : "error"} label={d.stats.validation.ok ? "valid" : "issues"} /> : <span className="text-xs text-slate-400">not run</span>}</td>
                  <td className="text-xs text-slate-500">{fmtTime(d.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <Empty>No datasets yet. Import one.</Empty>}
      </Card>
      {sel && (
        <Card className="mt-4" testid="dataset-detail" title={<span>{sel.name} <span className="ml-2 break-all font-mono text-[11px] font-normal text-slate-400">{sel.path}</span></span>}>
          <Tabs value={tab} onChange={setTab} tabs={[["analytics", "Analytics"], ["quality", "Validation"], ["preview", "Preview (ground-truth boxes)"]]} />
          {tab === "analytics" && <DatasetAnalytics ds={sel} />}
          {tab === "quality" && <div>
            <div className="mb-3 flex items-center gap-2"><Button data-testid="validate" disabled={!!validating} onClick={validate}>{validating ? "Validating…" : "Validate"}</Button></div>
            {sel.source?.type === "roboflow" && <div className="mb-2 text-xs">Roboflow {sel.source.project} v{sel.source.version} · license: {sel.source.provenance?.license ?? "see Universe page"}</div>}
            {sel.class_map?.original_names && <div className="mb-3 text-xs text-slate-600">Original classes: {Object.values(sel.class_map.original_names).join(", ") || "—"} → logo_watermark{sel.class_map.kept_classes !== "all" ? ` (kept ids ${sel.class_map.kept_classes.join(", ")})` : ""}</div>}
            {sel.source?.conversion?.original_names && <div className="mb-3 text-xs text-slate-600">Original classes: {Object.values(sel.source.conversion.original_names).join(", ")} → logo_watermark</div>}
            {validating && <Progress className="mb-3" value={validating.progress?.fraction} />}
            <Validation v={sel.stats?.validation} />
          </div>}
          {tab === "preview" && <Gallery ds={sel} />}
        </Card>
      )}
      <ImportDialog open={importOpen} onClose={() => setImportOpen(false)} onQueued={() => load()} />
    </div>
  );
}
