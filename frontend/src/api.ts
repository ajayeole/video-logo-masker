// Thin fetch wrapper for the Studio FastAPI backend. Errors carry the backend's `detail` message.
export type Json = any; // eslint-disable-line @typescript-eslint/no-explicit-any

export interface Job {
  id: number; kind: string; queue: string; status: string; title: string; params: Json; progress: Json; result: Json;
  error: string | null; log_path: string | null; created: number; started: number | null; finished: number | null;
  updated: number; cancel_requested: number; parent_id: number | null; events?: Json[];
}
export interface Dataset {
  id: number; name: string; kind: string; path: string; source: Json; class_map: Json; stats: Json; status: string;
  created: number; splits?: string[];
}
export interface Model {
  id: number; name: string; path: string; sha256: string; kind: string; source: Json; created: number; metrics: Json;
  meta: Json; approved: number; active?: boolean; exists?: boolean; job_id: number | null;
  version?: number | null; parent_id?: number | null; notes?: string | null; tags?: string[] | null; lineage?: Json; deleted?: number;
}
export interface Export {
  id: number; job_id: number; input: string; output: string | null; status: string; error: string | null;
  report: string | null; model: string; model_sha: string; config: Json; elapsed_s: number | null; speed: number | null;
  created: number; report_data?: Json; output_exists?: boolean; default_time?: number;
}

async function request<T>(method: string, path: string, body?: unknown, raw?: BodyInit): Promise<T> {
  const r = await fetch(path, {
    method,
    headers: body !== undefined ? { "content-type": "application/json" } : undefined,
    body: raw ?? (body !== undefined ? JSON.stringify(body) : undefined),
  });
  const text = await r.text();
  let data: Json = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!r.ok) {
    const d = data?.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((x: Json) => `${(x.loc ?? []).join(".")}: ${x.msg}`).join("; ") : `${r.status} ${r.statusText}`;
    throw new Error(msg);
  }
  return data as T;
}

export const api = {
  get: <T = Json>(p: string) => request<T>("GET", p),
  post: <T = Json>(p: string, body: unknown = {}) => request<T>("POST", p, body),
  del: <T = Json>(p: string) => request<T>("DELETE", p),
  request: <T = Json>(method: string, p: string, body?: unknown) => request<T>(method, p, body),
  upload: <T = Json>(p: string, file: File) => { const f = new FormData(); f.append("file", file); return request<T>("POST", p, undefined, f); },
};

export const ACTIVE = ["queued", "starting", "waiting_gpu", "running"];
export const isActive = (j?: Job | null) => !!j && ACTIVE.includes(j.status);
export const fmtTime = (t?: number | null) => (t ? new Date(t * 1000).toLocaleString() : "—");
export const fmtDur = (s?: number | null) => (s == null ? "—" : s < 90 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
export const base = (p?: string | null) => (p ? p.split("/").pop() ?? p : "—");
export const pct = (x?: number | null, d = 1) => (x == null ? "—" : `${(x * 100).toFixed(d)}%`);
