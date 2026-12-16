// Server-side file browser (the backend runs on this machine, so paths are real local paths).
import { useEffect, useState } from "react";
import { api, type Json } from "./api";
import { Button, ErrorBox, Modal } from "./ui";

export type PickMode = "videos" | "folder" | "zip" | "dataset";

export function PathPicker({ open, mode, onClose, onPick, start }: { open: boolean; mode: PickMode; onClose: () => void; onPick: (paths: string[]) => void; start?: string }) {
  const [dir, setDir] = useState<Json>(null);
  const [sel, setSel] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const show = mode === "videos" ? "video" : mode === "zip" ? "zip" : "dir";
  const load = (p?: string) =>
    api.get(`/api/fs?show=${show}${p ? `&path=${encodeURIComponent(p)}` : ""}`).then((d) => { setDir(d); setErr(null); }).catch((e) => setErr(e.message));
  useEffect(() => { if (open) { setSel([]); load(start); } }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  const toggle = (p: string) => setSel((s) => (mode === "videos" ? (s.includes(p) ? s.filter((x) => x !== p) : [...s, p]) : [p]));
  const title = { videos: "Select videos", folder: "Select a folder", zip: "Select a ZIP archive", dataset: "Select a dataset folder" }[mode];
  return (
    <Modal open={open} title={title} onClose={onClose} wide>
      <ErrorBox error={err} />
      <div className="mb-2 flex flex-wrap gap-1">
        {(dir?.shortcuts ?? []).map((s: string) => <Button key={s} kind="ghost" className="!px-2 !py-0.5 text-xs" onClick={() => load(s)}>{s.split("/").slice(-2).join("/")}</Button>)}
      </div>
      <div className="mb-2 flex items-center gap-2">
        <Button onClick={() => load(dir?.parent)} disabled={!dir}>↑ Up</Button>
        <input className="flex-1 font-mono text-xs" value={dir?.path ?? ""} onChange={(e) => setDir({ ...dir, path: e.target.value })} onKeyDown={(e) => e.key === "Enter" && load((e.target as HTMLInputElement).value)} />
      </div>
      <div className="h-80 overflow-auto rounded-md border border-slate-200">
        {(dir?.entries ?? []).map((e: Json) => (
          <div key={e.path} data-testid="fs-entry" className={`flex cursor-pointer items-center gap-2 px-3 py-1.5 text-sm hover:bg-slate-50 ${sel.includes(e.path) ? "bg-indigo-50" : ""}`}
               onClick={() => (e.type === "dir" && mode === "videos") || (e.type === "dir" && mode === "zip") ? load(e.path) : toggle(e.path)}
               onDoubleClick={() => e.type === "dir" && load(e.path)}>
            <span className="w-5 text-center">{e.type === "dir" ? "📁" : e.type === "video" ? "🎞" : "🗜"}</span>
            <span className="flex-1 truncate">{e.name}</span>
            {e.size != null && <span className="text-xs text-slate-400">{(e.size / 1e6).toFixed(1)} MB</span>}
          </div>
        ))}
        {dir && !dir.entries.length && <div className="p-4 text-center text-sm text-slate-400">Empty folder</div>}
      </div>
      <div className="mt-3 flex items-center justify-between gap-2">
        <span className="truncate text-xs text-slate-500">{mode === "folder" || mode === "dataset" ? "Click a folder to select it, double-click to open it." : `${sel.length} selected`}</span>
        <div className="flex gap-2">
          {(mode === "folder" || mode === "dataset" || mode === "videos") && dir && (
            <Button onClick={() => { onPick([dir.path]); onClose(); }}>Use current folder</Button>
          )}
          <Button kind="primary" disabled={!sel.length} onClick={() => { onPick(sel); onClose(); }}>Select</Button>
        </div>
      </div>
    </Modal>
  );
}
