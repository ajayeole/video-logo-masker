// WebSocket live state: jobs (pushed when they change), system stats and worker heartbeats.
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { Job, Json } from "./api";

interface Live { connected: boolean; jobs: Record<number, Job>; system: Json; workers: Json; gpuHistory: number[]; version: number }
const Ctx = createContext<Live>({ connected: false, jobs: {}, system: null, workers: {}, gpuHistory: [], version: 0 });

export function LiveProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<Live>({ connected: false, jobs: {}, system: null, workers: {}, gpuHistory: [], version: 0 });
  const retry = useRef<number | undefined>(undefined);
  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    const connect = () => {
      ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
      ws.onopen = () => setState((s) => ({ ...s, connected: true }));
      ws.onclose = () => {
        setState((s) => ({ ...s, connected: false }));
        if (!closed) retry.current = window.setTimeout(connect, 2000);
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        setState((s) => {
          const jobs = { ...s.jobs };
          let changed = false;
          for (const j of (msg.jobs ?? []) as Job[]) {
            if (!jobs[j.id] || jobs[j.id].updated !== j.updated) changed = true;
            jobs[j.id] = j;
          }
          const util = msg.system?.gpu?.util;
          const gpuHistory = util == null ? s.gpuHistory : [...s.gpuHistory, util].slice(-80);
          return { connected: true, jobs, system: msg.system ?? s.system, workers: msg.workers ?? s.workers, gpuHistory,
                   version: changed ? s.version + 1 : s.version };
        });
      };
    };
    connect();
    return () => { closed = true; window.clearTimeout(retry.current); ws?.close(); };
  }, []);
  return <Ctx.Provider value={state}>{children}</Ctx.Provider>;
}

export const useLive = () => useContext(Ctx);

export function useJobs(kinds: string[]): Job[] {
  const { jobs } = useLive();
  return Object.values(jobs).filter((j) => kinds.includes(j.kind)).sort((a, b) => b.id - a.id);
}
