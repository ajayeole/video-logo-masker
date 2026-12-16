import { NavLink, Route, Routes } from "react-router-dom";
import { useLive } from "./live";
import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import Training from "./pages/Training";
import Processing from "./pages/Processing";
import Exports from "./pages/Exports";
import Experiments from "./pages/Experiments";
import Models from "./pages/Models";
import Queue from "./pages/Queue";
import DatasetBuild from "./pages/DatasetBuild";

const NAV: [string, string, string][] = [
  ["/", "Dashboard", "▦"],
  ["/datasets", "Datasets", "🗂"],
  ["/training", "Training", "⚙"],
  ["/experiments", "Experiments", "≋"],
  ["/models", "Models", "◆"],
  ["/processing", "Video Processing", "🎞"],
  ["/exports", "Export & History", "⇩"],
  ["/queue", "GPU Queue", "☰"],
];

export default function App() {
  const { connected, workers } = useLive();
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-slate-200 bg-white">
        <div className="px-5 py-4">
          <div className="text-base font-bold text-slate-800">Logo Masking Studio</div>
          <div className="text-xs text-slate-400">YOLO11 · logo_watermark</div>
        </div>
        <nav className="flex flex-col gap-0.5 px-3">
          {NAV.map(([to, label, icon]) => (
            <NavLink key={to} to={to} end={to === "/"} data-testid={`nav-${label.split(" ")[0].toLowerCase()}`}
              className={({ isActive }) => `flex items-center gap-2 rounded-md px-3 py-2 text-sm font-medium ${isActive ? "bg-indigo-50 text-indigo-700" : "text-slate-600 hover:bg-slate-50"}`}>
              <span className="w-5 text-center">{icon}</span>{label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto space-y-1 border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
          <div className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${connected ? "bg-emerald-500" : "bg-red-500"}`} />API {connected ? "live" : "disconnected"}</div>
          {["train", "video", "cpu"].map((q) => (
            <div key={q} className="flex items-center gap-2" data-testid={`worker-${q}`}>
              <span className={`h-2 w-2 rounded-full ${workers?.[q]?.alive ? "bg-emerald-500" : "bg-slate-300"}`} />
              {q} worker {workers?.[q]?.alive ? (workers[q].job ? `· job #${workers[q].job}` : "· idle") : "· offline"}
            </div>
          ))}
        </div>
      </aside>
      <main className="min-w-0 flex-1 p-6">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/datasets/build" element={<DatasetBuild />} />
          <Route path="/queue" element={<Queue />} />
          <Route path="/training" element={<Training />} />
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/models" element={<Models />} />
          <Route path="/processing" element={<Processing />} />
          <Route path="/exports" element={<Exports />} />
          <Route path="*" element={<div className="text-slate-500">Page not found.</div>} />
        </Routes>
      </main>
    </div>
  );
}
