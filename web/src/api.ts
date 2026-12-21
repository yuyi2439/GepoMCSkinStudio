import { t } from "./i18n";
export interface HardwareInfo {
  device: string;
  dtype: string;
  text_encoder_device: string;
  recommended_max_batch: number;
  device_name: string;
  vram_gib: number;
  compute_capability: string | null;
  bf16_supported: boolean;
  bf16_native: boolean;
  notes: string[];
}

export interface StatusResponse {
  vendor: { path: string; ready: boolean; missing: string[] };
  model: {
    model_dir: string;
    hf_home: string;
    ready: boolean;
    missing: string[];
    tokenizer_bundled: boolean;
    clip_cached: boolean;
  };
  hardware: HardwareInfo;
  model_loaded: boolean;
  offline: boolean;
  outputs_dir: string;
}

export interface PresetItem {
  id: string;
  label: string;
  model_type: "alex" | "steve";
  prompt: string;
}

export interface PresetsResponse {
  presets: PresetItem[];
  prompt_guide: string;
}

export interface SkinVariant {
  id: string;
  seed: number | null;
  file: string;
  url: string;
  final_metrics?: Record<string, number> | null;
}

export interface SkinBatch {
  batch_id: string;
  prompt: string;
  formatted_prompt?: string;
  model_type: "alex" | "steve";
  steps?: number | null;
  guidance_scale?: number | null;
  batch_size: number;
  total_elapsed_seconds?: number | null;
  avg_seconds_per_image?: number | null;
  dtype?: string | null;
  created_at?: string | null;
  items: SkinVariant[];
}

export interface GeneratePayload {
  prompt: string;
  model_type: "alex" | "steve";
  seed: number;
  steps: number;
  guidance_scale: number;
  num_images: number;
}

export interface GenerateStreamHandlers {
  onStatus: (phase: string, message: string) => void;
  onProgress: (step: number, totalSteps: number, percent: number, elapsedSeconds: number) => void;
  onDone: (batch: SkinBatch) => void;
  onError: (message: string) => void;
}

export async function fetchStatus(): Promise<StatusResponse> {
  const res = await fetch("/api/status");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchPresets(): Promise<PresetsResponse> {
  const res = await fetch("/api/presets");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchGallery(): Promise<SkinBatch[]> {
  const res = await fetch("/api/gallery");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = (await res.json()) as { batches: SkinBatch[] };
  return data.batches;
}

export async function streamGenerate(
  payload: GeneratePayload,
  handlers: GenerateStreamHandlers,
): Promise<void> {
  const res = await fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || t(`Generation failed (HTTP ${res.status})`, `生成请求失败（HTTP ${res.status}）`));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() ?? "";

    for (const chunk of chunks) {
      if (!chunk.trim() || chunk.startsWith(":")) continue;
      let event = "message";
      let dataLine = "";
      for (const line of chunk.split("\n")) {
        if (line.startsWith("event:")) {
          event = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLine += line.slice(5).trim();
        }
      }
      if (!dataLine) continue;
      const data = JSON.parse(dataLine);
      if (event === "status") {
        handlers.onStatus(data.phase, data.message);
      } else if (event === "progress") {
        handlers.onProgress(data.step, data.total_steps, data.percent, data.elapsed_seconds);
      } else if (event === "done") {
        handlers.onDone(data.batch as SkinBatch);
      } else if (event === "error") {
        handlers.onError(data.message);
      }
    }
  }
}
