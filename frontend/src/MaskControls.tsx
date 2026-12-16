import { useEffect, useState } from "react";
import type { Json } from "./api";
import { Button, Field } from "./ui";

// Mask style controls (keys of configs/mvp_pipeline.yaml `mask:`) + a live one-frame preview rendered by the backend
// with the same code the pipe renderer uses (/api/process/mask_preview).
export const MASK_KEYS = ["mask.type", "mask.color", "mask.opacity", "mask.blur_strength", "mask.pixel_size", "mask.padding_px"];
const APPLIES: Record<string, string[]> = {
  solid: ["mask.type", "mask.color", "mask.opacity", "mask.padding_px"],
  blur: ["mask.type", "mask.blur_strength", "mask.padding_px"],
  pixelate: ["mask.type", "mask.pixel_size", "mask.padding_px"],
};
/** Drop mask.* overrides that do not apply to the chosen type (so saved job settings only show what was used). */
export function relevantMask(changed: Record<string, Json>, type: string): Record<string, Json> {
  const keep = APPLIES[type] ?? APPLIES.solid;
  return Object.fromEntries(Object.entries(changed).filter(([k]) => !k.startsWith("mask.") || keep.includes(k)));
}

export function maskSummary(m: Json): string {
  if (!m) return "solid #ffffff";
  const pad = m.padding_px ? ` · +${m.padding_px}px` : "";
  if (m.type === "blur") return `blur ${m.blur_strength != null ? `σ${m.blur_strength}` : "(config strength)"}${pad}`;
  if (m.type === "pixelate") return `pixelate ${m.pixel_size != null ? `${m.pixel_size}px` : "(config block size)"}${pad}`;
  const hex = m.color_hex ?? (Array.isArray(m.color_rgb) ? `#${m.color_rgb.map((x: number) => x.toString(16).padStart(2, "0")).join("")}` : "#ffffff");
  return `solid ${hex}${m.opacity != null && m.opacity < 1 ? ` @ ${m.opacity}` : ""}${pad}`;
}

/** Same as maskSummary, from flat job settings (dotted mask.* keys; missing keys = config defaults). */
export function maskSummaryFromSettings(s: Json): string | null {
  if (!s) return null;
  const has = Object.keys(s).some((k) => k.startsWith("mask.") || k === "mask_color");
  if (!has) return null;
  const t = s["mask.type"] ?? "solid";
  if (!s["mask.type"] && s.mask_color && !s["mask.color"]) return maskSummary({ type: "solid", color_hex: s.mask_color });
  return maskSummary({ type: t, color_hex: s["mask.color"], opacity: s["mask.opacity"], blur_strength: s["mask.blur_strength"],
    pixel_size: s["mask.pixel_size"], padding_px: s["mask.padding_px"] });
}

function Slider({ testid, label, min, max, step, value, unit, onChange }: { testid: string; label: string; min: number; max: number; step: number; value: number; unit?: string; onChange: (v: number) => void }) {
  return (
    <Field label={label}>
      <div className="flex items-center gap-2">
        <input type="range" data-testid={testid} min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="flex-1 border-0 p-0" />
        <span className="w-14 text-right font-mono text-xs" data-testid={`${testid}-value`}>{value}{unit ?? ""}</span>
      </div>
    </Field>
  );
}

export function MaskControls({ vals, set, video }: { vals: Record<string, Json>; set: (k: string, v: Json) => void; video?: string }) {
  const type = String(vals["mask.type"] ?? "solid");
  const color = String(vals["mask.color"] ?? "#ffffff");
  const opacity = Number(vals["mask.opacity"] ?? 1);
  const blur = Number(vals["mask.blur_strength"] ?? 20);
  const pix = Number(vals["mask.pixel_size"] ?? 16);
  const pad = Number(vals["mask.padding_px"] ?? 0);
  const [img, setImg] = useState<string | null>(null);
  const [where, setWhere] = useState("");
  const [perr, setPerr] = useState<string | null>(null);
  useEffect(() => {
    const q = new URLSearchParams({ type, color, opacity: String(opacity), blur_strength: String(blur), pixel_size: String(pix), padding_px: String(pad) });
    if (video) q.set("path", video);
    let url: string | null = null;
    let live = true;
    const h = window.setTimeout(() => {
      fetch(`/api/process/mask_preview?${q}`).then(async (r) => {
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? r.statusText);
        const w = r.headers.get("X-Mask-Box") ?? "";
        const b = await r.blob();
        if (!live) return;
        url = URL.createObjectURL(b);
        setImg((old) => { if (old) URL.revokeObjectURL(old); return url; });
        setWhere(w); setPerr(null);
      }).catch((e) => live && setPerr(String(e.message ?? e)));
    }, 250);
    return () => { live = false; window.clearTimeout(h); };
  }, [type, color, opacity, blur, pix, pad, video]);
  return (
    <div className="mb-4 rounded-md border border-slate-100 p-3" data-testid="mask-controls">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <Field label="Mask type" hint="how the logo box is covered">
          <select data-testid="mask-type" value={type} onChange={(e) => set("mask.type", e.target.value)}>
            <option value="solid">Solid colour</option><option value="blur">Blur</option><option value="pixelate">Pixelate</option>
          </select>
        </Field>
        {type === "solid" && <>
          <Field label="Colour"><div className="flex items-center gap-2">
            <input type="color" data-testid="mask-color" value={color} onChange={(e) => set("mask.color", e.target.value)} />
            <span className="font-mono text-xs">{color}</span>
            {color !== "#ffffff" && <Button kind="ghost" className="!py-0" onClick={() => set("mask.color", "#ffffff")}>white</Button>}
            {color !== "#000000" && <Button kind="ghost" className="!py-0" onClick={() => set("mask.color", "#000000")}>black</Button>}
          </div></Field>
          <Slider testid="mask-opacity" label="Opacity" min={0.05} max={1} step={0.05} value={opacity} onChange={(v) => set("mask.opacity", v)} />
        </>}
        {type === "blur" && <Slider testid="blur-strength" label="Blur strength (σ, px)" min={2} max={80} step={1} value={blur} onChange={(v) => set("mask.blur_strength", v)} />}
        {type === "pixelate" && <Slider testid="pixel-size" label="Pixel block size" min={4} max={64} step={1} value={pix} unit="px" onChange={(v) => set("mask.pixel_size", v)} />}
        <Slider testid="mask-padding" label="Extra padding" min={0} max={40} step={1} value={pad} unit="px" onChange={(v) => set("mask.padding_px", v)} />
      </div>
      <div className="mt-3">
        {perr ? <div className="text-xs text-red-600" data-testid="mask-preview-error">preview: {perr}</div> :
          img && <img data-testid="mask-preview" src={img} alt="mask preview" className="max-w-full rounded-md border border-slate-200" />}
        <p className="mt-1 text-[11px] text-slate-400" data-testid="mask-preview-note">
          Preview{video ? ` on a frame of ${video.split("/").pop()}` : " on a sample image"} ({where === "target of the last export" ? "box = target of the last export of this video" : where === "sample" ? "sample logo" : "example box top-right; the real box comes from detection"}), yellow outline = box; right: zoom.
          Sizes are in source pixels. Padding adds to the tracker's box growth (Mask timing & box growth ▸ Box padding).
        </p>
      </div>
    </div>
  );
}
