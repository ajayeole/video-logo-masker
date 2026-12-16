import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, fmtDur, fmtTime, type Dataset, type Json, type Model } from "../api";
import { useLive } from "../live";
import { Badge, Button, Card, Empty, ErrorBox, Modal, PageHeader } from "../ui";

const f3 = (v: Json) => (v == null ? "—" : Number(v).toFixed(3));
const short = (s?: string | null, n = 12) => (s ? s.slice(0, n) : "—");
const ACTION: Record<string, string> = { approved: "Approved for inference", rollback: "Rolled back", registered: "Registered", edited: "Notes/tags edited", deleted: "Deleted" };

function EvalDialog({ model, datasets, onClose }: { model: Model | null; datasets: Dataset[]; onClose: () => void }) {
  const [ids, setIds] = useState<number[]>([]);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setIds([]); setErr(null); }, [model]);
  const go = async () => { try { await api.post(`/api/models/${model!.id}/evaluate`, { dataset_ids: ids }); onClose(); } catch (e) { setErr((e as Error).message); } };
  return (
    <Modal open={!!model} title={`Evaluate ${model?.name}`} onClose={onClose}>
      <ErrorBox error={err} />
      <p className="mb-2 text-xs text-slate-500">Each dataset's test (and extra) splits are evaluated; datasets without them use val. Runs on the training worker and waits for the GPU if needed. Results appear on the Training page and here.</p>
      <div className="mb-3 space-y-1">{datasets.filter((d) => d.status === "ready").map((d) => (
        <label key={d.id} className="flex items-center gap-2 text-sm"><input type="checkbox" checked={ids.includes(d.id)} onChange={(e) => setIds((s) => (e.target.checked ? [...s, d.id] : s.filter((x) => x !== d.id)))} />{d.name}</label>))}</div>
      <Button kind="primary" disabled={!ids.length} onClick={go}>Start evaluation</Button>
    </Modal>
  );
}

function Metrics({ m }: { m: Json }) {
  const ev = m.metrics?.eval ?? {};
  const rows = Object.entries(ev).filter(([, v]: [string, Json]) => v?.mAP50 != null) as [string, Json][];
  const vb = m.metrics?.val_best;
  return (
    <div className="space-y-2">
      {vb?.["metrics/mAP50(B)"] != null && <div className="text-xs">Best validation epoch {vb.epoch}: mAP50 <b>{f3(vb["metrics/mAP50(B)"])}</b>, mAP50-95 {f3(vb["metrics/mAP50-95(B)"])}</div>}
      {rows.length ? <table><thead><tr><th>Test set</th><th>Images</th><th>P</th><th>R</th><th>mAP50</th><th>mAP50-95</th><th>FP-image rate @0.25</th></tr></thead>
        <tbody>{rows.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.images}</td><td>{f3(v.precision)}</td><td>{f3(v.recall)}</td><td>{f3(v.mAP50)}</td><td>{f3(v.mAP50_95)}</td><td>{f3(v["at_conf_0.25"]?.fp_image_rate)}</td></tr>)}</tbody></table>
        : <div className="text-xs text-slate-400">No test-set metrics recorded.</div>}
      {(m.metrics?.evals ?? []).map((e: Json) => <div key={e.job_id} className="text-xs">Evaluation job #{e.job_id} ({e.time}) on {e.datasets.join(", ")}: {Object.entries(e.eval ?? {}).map(([k, v]: [string, Json]) => `${k} mAP50 ${f3(v.mAP50)} R ${f3(v.recall)}`).join(" · ")}</div>)}
    </div>
  );
}

function Detail({ id, datasets, onChanged }: { id: number; datasets: Dataset[]; onChanged: (id?: number) => void }) {
  const [m, setM] = useState<Json>(null);
  const [notes, setNotes] = useState("");
  const [tags, setTags] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [evalOpen, setEvalOpen] = useState(false);
  const { version } = useLive();
  const load = () => api.get(`/api/models/${id}`).then((d) => { setM(d); setNotes(d.notes ?? ""); setTags((d.tags ?? []).join(", ")); }).catch((e) => setErr(e.message));
  useEffect(() => { setM(null); setErr(null); setMsg(null); load(); }, [id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (m) api.get(`/api/models/${id}`).then((d) => setM((o: Json) => ({ ...d, notes: o?.notes, tags: o?.tags }))).catch(() => {}); }, [version]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!m) return <Card><ErrorBox error={err} />{!err && <Empty>Loading…</Empty>}</Card>;
  const act = async (fn: () => Promise<unknown>, ok: string) => { setErr(null); try { await fn(); setMsg(ok); await load(); onChanged(); } catch (e) { setErr((e as Error).message); } };
  const lin = m.lineage ?? {};
  const trained = m.kind === "trained";
  const studioTrained = trained && (m as Json).source?.type === "studio_training";
  return (
    <Card testid="model-detail" title={<span>{m.version ? `v${m.version} · ` : ""}{m.name} {m.active && <Badge status="done" label={m.approved ? "Approved · active" : "Active (pipeline config default)"} />}{m.deleted ? <Badge status="error" label="deleted" /> : null}</span>}
      actions={!m.deleted && <>
        {trained && !m.approved && <Button kind="primary" data-testid="approve" disabled={!m.exists} onClick={() => act(() => api.post(`/api/models/${m.id}/approve`, { note: notes || null }), `${m.name} is now the active inference model`)}>Approve for inference</Button>}
        {trained && <Button data-testid="evaluate" onClick={() => setEvalOpen(true)}>Evaluate</Button>}
        {m.exists && <a className="inline-flex items-center rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50" data-testid="download" href={`/api/models/${m.id}/download`}>Download .pt</a>}
        {m.exists && <a className="inline-flex items-center rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50" data-testid="bundle" href={`/api/models/${m.id}/bundle`}>Export bundle (.zip)</a>}
      </>}>
      <ErrorBox error={err} onClose={() => setErr(null)} />
      <span hidden data-testid="detail-id">{m.id}</span>
      {msg && <div className="mb-3 rounded-md bg-emerald-50 px-3 py-2 text-xs text-emerald-800" data-testid="model-msg">{msg}</div>}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="space-y-3 text-sm">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div><div className="text-slate-500">sha256</div><span className="break-all font-mono">{m.sha256}</span></div>
            <div><div className="text-slate-500">File</div><span className="break-all font-mono">{m.path}</span> {m.size_bytes ? `(${(m.size_bytes / 1e6).toFixed(1)} MB)` : m.exists ? "" : <Badge status="error" label="missing" />}</div>
            <div><div className="text-slate-500">Git commit</div><span className="font-mono">{short(lin.git_commit)}</span></div>
            <div><div className="text-slate-500">Registered</div>{fmtTime(m.created)}{lin.train_seconds ? ` · trained in ${fmtDur(lin.train_seconds)}` : ""}</div>
            <div><div className="text-slate-500">Dataset fingerprint</div>{(lin.datasets ?? []).map((d: Json) => <div key={d.name}>{d.name} <span className="font-mono text-slate-500">{short(d.fingerprint) ?? ""}</span></div>)}{lin.dataset_manifest_sha256 && <div className="text-slate-500">manifest sha <span className="font-mono">{short(lin.dataset_manifest_sha256)}</span></div>}{!(lin.datasets ?? []).length && !lin.dataset_manifest_sha256 && "—"}</div>
            <div><div className="text-slate-500">Config</div><span className="break-all font-mono">{lin.config_path ?? (lin.run_dir ? `${lin.run_dir}/run_record.json` : "—")}</span>
              {lin.train && <div className="mt-1 text-slate-600">{["epochs", "imgsz", "batch", "lr0", "optimizer", "mosaic", "mixup"].filter((k) => lin.train[k] != null).map((k) => `${k}=${lin.train[k]}`).join(" · ")}</div>}</div>
          </div>
          <div data-testid="lineage"><div className="mb-1 text-xs font-semibold text-slate-600">Lineage</div>
            <div className="flex flex-wrap items-center gap-1 text-xs">
              {[...m.ancestors].reverse().map((a: Json) => <span key={a.id} className="flex items-center gap-1"><button className="rounded bg-slate-100 px-2 py-1 hover:bg-indigo-50" onClick={() => onChanged(a.id)}>{a.version ? `v${a.version} ` : ""}{a.name}{a.kind === "pretrained" ? " (COCO)" : ""}{a.deleted ? " · deleted" : ""}</button>→</span>)}
              <span className="rounded bg-indigo-600 px-2 py-1 text-white">{m.version ? `v${m.version} ` : ""}{m.name}</span>
              {m.children.length > 0 && <span>→ {m.children.map((c: Json) => <button key={c.id} className="mr-1 rounded bg-slate-100 px-2 py-1 hover:bg-indigo-50" onClick={() => onChanged(c.id)}>{c.version ? `v${c.version} ` : ""}{c.name}{c.deleted ? " · deleted" : ""}</button>)}</span>}
            </div>
            {!m.ancestors.length && trained && <div className="mt-1 text-[11px] text-slate-400">Parent checkpoint not found in the registry.</div>}
            {lin.run_dir && <div className="mt-1 text-[11px] text-slate-500">Run: <span className="font-mono">{lin.run_dir}</span> · <Link className="text-indigo-600 hover:underline" to={`/experiments?ids=${encodeURIComponent((lin.run_dir.includes("/experiments/") ? "studio:" : "runs:") + lin.run_dir.split("/").pop())}`}>open in Experiments</Link></div>}
          </div>
          <div><div className="mb-1 text-xs font-semibold text-slate-600">Metrics</div><Metrics m={m} /></div>
        </div>
        <div className="space-y-3">
          {!m.deleted && <div className="space-y-2">
            <div className="text-xs font-semibold text-slate-600">Notes & tags</div>
            <textarea data-testid="notes" rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="What changed, known weaknesses, where it was used…" />
            <input data-testid="tags" value={tags} onChange={(e) => setTags(e.target.value)} placeholder="tags, comma separated (e.g. baseline, cbc)" />
            <Button data-testid="save-info" onClick={() => act(() => api.request("PATCH", `/api/models/${m.id}`, { notes, tags: tags.split(",").map((t) => t.trim()).filter(Boolean) }), "Saved notes and tags")}>Save</Button>
          </div>}
          <div data-testid="history"><div className="mb-1 text-xs font-semibold text-slate-600">History</div>
            {m.events.length ? <table><tbody>{m.events.map((e: Json) => <tr key={e.id}><td className="whitespace-nowrap text-xs text-slate-500">{fmtTime(e.ts)}</td><td className="text-xs">{ACTION[e.action] ?? e.action}{e.detail?.previous_name ? ` (previously ${e.detail.previous_name})` : ""}{e.detail?.note ? ` · ${e.detail.note}` : ""}{e.detail?.job_id ? ` · job #${e.detail.job_id}` : ""}{e.detail?.tags ? ` · tags ${e.detail.tags.join(", ")}` : ""}</td></tr>)}</tbody></table> : <div className="text-xs text-slate-400">No events.</div>}
          </div>
          {!m.deleted && <div className="rounded-md border border-red-100 p-3">
            <div className="mb-1 text-xs font-semibold text-red-700">{studioTrained ? "Delete checkpoint" : "Remove from registry"}</div>
            {m.delete_blockers.length ? <ul className="mb-2 list-disc pl-4 text-xs text-slate-600" data-testid="delete-blockers">{m.delete_blockers.map((b: string) => <li key={b}>{b}</li>)}</ul>
              : <div className="mb-2 text-xs text-slate-600">Deletes the checkpoint file under the Studio folder. The registry entry stays (marked deleted) so lineage and history remain readable; the experiment folder and logs are kept.</div>}
            <Button kind="danger" data-testid="delete-model" disabled={m.delete_blockers.length > 0} onClick={() => confirm(`Delete ${m.name}${m.version ? ` (v${m.version})` : ""}? The checkpoint file is removed.`) && act(() => api.del(`/api/models/${m.id}${!studioTrained && confirm("Also delete the weights file from disk? (Cancel keeps the file.)") ? "?delete_file=true" : ""}`), `${m.name} removed`)}>{studioTrained ? "Delete" : "Remove"}</Button>
          </div>}
        </div>
      </div>
      <EvalDialog model={evalOpen ? m : null} datasets={datasets} onClose={() => setEvalOpen(false)} />
    </Card>
  );
}

export default function Models() {
  const [params, setParams] = useSearchParams();
  const [models, setModels] = useState<Model[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [deleted, setDeleted] = useState(false);
  const [hist, setHist] = useState<Json[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const { version } = useLive();
  const selId = Number(params.get("id")) || null;
  const load = () => Promise.all([api.get<Model[]>(`/api/models?include_deleted=${deleted}`).then(setModels), api.get<Dataset[]>("/api/datasets").then(setDatasets), api.get<Json[]>("/api/models/history?limit=20").then(setHist)]).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [version, deleted]); // eslint-disable-line react-hooks/exhaustive-deps
  const active = models.find((m) => m.active);
  const sel = selId ?? active?.id ?? models[0]?.id ?? null;
  const pick = (id?: number) => { if (id) setParams({ id: String(id) }); load(); };
  const lastApproval = hist.find((e) => ["approved", "rollback"].includes(e.action));
  const rollback = async () => { setErr(null); try { const r = await api.post("/api/models/rollback"); setMsg(`Rolled back from ${r.from.name} to ${r.active ? r.active.name + (r.active.active_source === "approved" ? "" : " (pipeline config default)") : "the pipeline config default"}`); load(); } catch (e) { setErr((e as Error).message); } };
  return (
    <div data-testid="page-models">
      <PageHeader title="Models" sub="Versioned checkpoints with lineage. The approved model is used by Video Processing by default (the CLI keeps using configs/mvp_pipeline.yaml)."
        actions={<Button data-testid="rollback" disabled={!active?.approved} onClick={rollback} title={lastApproval?.detail?.previous_name ? `back to ${lastApproval.detail.previous_name}` : "back to the pipeline config default"}>↶ Roll back active model{active?.approved ? ` (${lastApproval?.detail?.previous_name ?? "config default"})` : ""}</Button>} />
      <ErrorBox error={err} onClose={() => setErr(null)} />
      {msg && <div className="mb-3 rounded-md bg-emerald-50 px-3 py-2 text-sm text-emerald-800" data-testid="rollback-msg">{msg}</div>}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card title="Registry" testid="models" actions={<label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={deleted} onChange={(e) => setDeleted(e.target.checked)} />show deleted</label>}>
          <div className="space-y-1">{models.map((m) => (
            <button key={m.id} data-testid={`model-${m.name}`} onClick={() => pick(m.id)} className={`block w-full rounded-md px-2 py-1.5 text-left text-sm ${sel === m.id ? "bg-indigo-50" : "hover:bg-slate-50"}`}>
              <div className="flex items-center justify-between gap-2"><span className="truncate font-medium">{m.version ? `v${m.version} · ` : ""}{m.name}</span>
                {m.active ? <Badge status="done" label={m.approved ? "active" : "config default"} /> : (m as Json).deleted ? <Badge status="cancelled" label="deleted" /> : m.exists === false ? <Badge status="error" label="missing" /> : <span className="text-[11px] text-slate-400">{m.kind}</span>}</div>
              <div className="text-[11px] text-slate-500">{fmtTime(m.created)}{(m as Json).tags?.length ? ` · ${(m as Json).tags.join(", ")}` : ""}</div>
            </button>))}</div>
          {!models.length && <Empty>No models.</Empty>}
          <div className="mt-3 border-t border-slate-100 pt-2"><div className="mb-1 text-xs font-semibold text-slate-600">Recent activations</div>
            {hist.filter((e) => ["approved", "rollback"].includes(e.action)).slice(0, 6).map((e) => <div key={e.id} className="text-[11px] text-slate-600">{fmtTime(e.ts)} · {ACTION[e.action]} {e.name ? `→ ${e.version ? `v${e.version} ` : ""}${e.name}` : `→ ${e.detail?.to ?? "config default"}`}</div>)}</div>
        </Card>
        <div className="xl:col-span-2">{sel ? <Detail id={sel} datasets={datasets} onChanged={(id?: number) => pick(id)} /> : <Card><Empty>Select a model.</Empty></Card>}</div>
      </div>
    </div>
  );
}
