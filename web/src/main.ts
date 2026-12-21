import { englishGuide, initLanguage, t } from "./i18n";
import "./style.css";
import {
  fetchGallery,
  fetchPresets,
  fetchStatus,
  streamGenerate,
  type PresetItem,
  type SkinBatch,
} from "./api";
import {
  GroupStageController,
  SkinStageController,
  type AnimationMode,
  type ModelGeometry,
} from "./viewer";

type ViewMode = "single" | "grid" | "atlas";

function mustEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el as T;
}

const statusPill = mustEl<HTMLDivElement>("status-pill");
const statusText = mustEl<HTMLSpanElement>("status-text");
const hwInfo = mustEl<HTMLDListElement>("hw-info");
const hwNotes = mustEl<HTMLParagraphElement>("hw-notes");

const presetSelect = mustEl<HTMLSelectElement>("preset-select");
const generateForm = mustEl<HTMLFormElement>("generate-form");
const promptInput = mustEl<HTMLTextAreaElement>("prompt-input");
const modelMismatchWarn = mustEl<HTMLSpanElement>("model-mismatch-warn");
const stepsInput = mustEl<HTMLInputElement>("steps-input");
const stepsValue = mustEl<HTMLElement>("steps-value");
const cfgInput = mustEl<HTMLInputElement>("cfg-input");
const cfgValue = mustEl<HTMLElement>("cfg-value");
const seedInput = mustEl<HTMLInputElement>("seed-input");
const randomSeedBtn = mustEl<HTMLButtonElement>("random-seed-btn");
const batchSelect = mustEl<HTMLSelectElement>("batch-select");
const batchInfoBtn = mustEl<HTMLButtonElement>("batch-info-btn");
const batchInfoTip = mustEl<HTMLDivElement>("batch-info-tip");
const generateBtn = mustEl<HTMLButtonElement>("generate-btn");

const progressBox = mustEl<HTMLDivElement>("progress-box");
const progressLabel = mustEl<HTMLSpanElement>("progress-label");
const progressElapsed = mustEl<HTMLSpanElement>("progress-elapsed");
const progressBar = mustEl<HTMLProgressElement>("progress-bar");
const errorBox = mustEl<HTMLDivElement>("error-box");

const viewer3dWrap = mustEl<HTMLDivElement>("viewer-3d-wrap");
const viewerGridWrap = mustEl<HTMLDivElement>("viewer-grid-wrap");
const skinCanvas = mustEl<HTMLCanvasElement>("skin-canvas");
const viewerEmpty = mustEl<HTMLDivElement>("viewer-empty");
const atlasView = mustEl<HTMLDivElement>("atlas-view");
const atlasImg = mustEl<HTMLImageElement>("atlas-img");
const batchStrip = mustEl<HTMLDivElement>("batch-strip");
const toggleGridBtn = mustEl<HTMLButtonElement>("toggle-grid-btn");
const toggleAtlasBtn = mustEl<HTMLButtonElement>("toggle-atlas-btn");
const downloadBtn = mustEl<HTMLAnchorElement>("download-btn");

const animSelect = mustEl<HTMLSelectElement>("anim-select");
const overlayToggle = mustEl<HTMLInputElement>("overlay-toggle");
const rotateToggle = mustEl<HTMLInputElement>("rotate-toggle");
const previewModelSelect = mustEl<HTMLSelectElement>("preview-model-select");
const bgSelect = mustEl<HTMLSelectElement>("bg-select");
const resetCameraBtn = mustEl<HTMLButtonElement>("reset-camera-btn");

const activeMeta = mustEl<HTMLDivElement>("active-meta");
const activePrompt = mustEl<HTMLParagraphElement>("active-prompt");
const activeStats = mustEl<HTMLParagraphElement>("active-stats");

const galleryGrid = mustEl<HTMLDivElement>("gallery-grid");
const refreshGalleryBtn = mustEl<HTMLButtonElement>("refresh-gallery-btn");

const openGuideBtn = mustEl<HTMLButtonElement>("open-guide-btn");
const promptGuideDialog = mustEl<HTMLDialogElement>("prompt-guide-dialog");
const promptGuideText = mustEl<HTMLTextAreaElement>("prompt-guide-text");
const copyGuideBtn = mustEl<HTMLButtonElement>("copy-guide-btn");
const copyFeedback = mustEl<HTMLSpanElement>("copy-feedback");

const stage = new SkinStageController(skinCanvas, viewer3dWrap);
const groupStage = new GroupStageController(viewerGridWrap);

let presets: PresetItem[] = [];
let galleryBatches: SkinBatch[] = [];
let activeBatch: SkinBatch | null = null;
let activeVariantIndex = 0;
let viewMode: ViewMode = "single";

const ALEX_MODEL_RE = /\balex\s+model\b/i;
const STEVE_MODEL_RE = /\bsteve\s+model\b/i;

function getSelectedModelType(): ModelGeometry {
  const checked = generateForm.querySelector<HTMLInputElement>(
    'input[name="model_type"]:checked',
  );
  return checked?.value === "alex" ? "alex" : "steve";
}

function setSelectedModelType(modelType: ModelGeometry): void {
  const target = generateForm.querySelector<HTMLInputElement>(
    `input[name="model_type"][value="${modelType}"]`,
  );
  if (target) target.checked = true;
}

function detectModelTypeFromPrompt(text: string): ModelGeometry | null {
  const hasAlex = ALEX_MODEL_RE.test(text);
  const hasSteve = STEVE_MODEL_RE.test(text);
  if (hasAlex && !hasSteve) return "alex";
  if (hasSteve && !hasAlex) return "steve";
  return null;
}

function updateModelMismatchWarning(): void {
  const text = promptInput.value;
  const hasAlex = ALEX_MODEL_RE.test(text);
  const hasSteve = STEVE_MODEL_RE.test(text);
  if (hasAlex && hasSteve) {
    modelMismatchWarn.hidden = false;
    modelMismatchWarn.textContent = t("⚠ Prompt includes both Steve and Alex", "⚠ Prompt 同时包含 steve 与 alex");
    return;
  }
  const detected: ModelGeometry | null = hasAlex ? "alex" : hasSteve ? "steve" : null;
  if (detected && detected !== getSelectedModelType()) {
    modelMismatchWarn.hidden = false;
    modelMismatchWarn.textContent = t(`⚠ Prompt specifies the ${detected} model`, `⚠ 与 Prompt 中 ${detected} model 不符`);
    return;
  }
  modelMismatchWarn.hidden = true;
  modelMismatchWarn.textContent = "";
}

function updateBatchInfoVisibility(): void {
  const isMulti = Number.parseInt(batchSelect.value, 10) > 1;
  batchInfoBtn.hidden = !isMulti;
  if (!isMulti && batchInfoTip.matches(":popover-open")) {
    batchInfoTip.hidePopover();
  }
}

function randomSeed(): number {
  return Math.floor(Math.random() * 2147483647);
}

function setAnchorLink(el: HTMLAnchorElement, url: string | null, filename?: string): void {
  if (!url) {
    el.removeAttribute("href");
    el.classList.add("is-disabled");
    el.setAttribute("aria-disabled", "true");
    return;
  }
  el.href = url;
  if (filename) el.download = filename;
  el.classList.remove("is-disabled");
  el.removeAttribute("aria-disabled");
}

function showError(msg: string | null): void {
  if (!msg) {
    errorBox.hidden = true;
    errorBox.textContent = "";
    return;
  }
  errorBox.hidden = false;
  errorBox.textContent = msg;
}

function applyBackgroundClass(bg: string): void {
  for (const target of [viewer3dWrap, viewerGridWrap, atlasView]) {
    target.classList.remove("bg-grid", "bg-dark", "bg-light");
    target.classList.add(`bg-${bg}`);
  }
}

function applyViewMode(mode: ViewMode): void {
  viewMode = mode;
  const isMulti = Boolean(activeBatch && activeBatch.items.length > 1);
  if (mode === "grid" && !isMulti) {
    viewMode = "single";
  }

  viewer3dWrap.hidden = viewMode !== "single";
  viewerGridWrap.hidden = viewMode !== "grid";
  atlasView.hidden = viewMode !== "atlas";

  stage.setPaused(viewMode !== "single");
  groupStage.setPaused(viewMode !== "grid");

  toggleGridBtn.hidden = !isMulti;
  toggleGridBtn.textContent = viewMode === "grid" ? t("Single view", "单人精看") : t("Show all", "整组同屏");
  toggleAtlasBtn.textContent = viewMode === "atlas" ? t("Back to 3D", "返回 3D 预览") : t("View 64×64 texture", "查看 64×64 展开图");
}

function renderActiveMeta(): void {
  if (!activeBatch) {
    activeMeta.hidden = true;
    return;
  }
  const item = activeBatch.items[activeVariantIndex] ?? activeBatch.items[0];
  activeMeta.hidden = false;
  activePrompt.textContent = activeBatch.formatted_prompt || activeBatch.prompt;

  const parts: string[] = [`model=${activeBatch.model_type}`];
  if (viewMode !== "grid" && item.seed !== null && item.seed !== undefined) {
    parts.push(`seed=${item.seed}`);
  }
  if (activeBatch.steps) parts.push(`steps=${activeBatch.steps}`);
  if (activeBatch.dtype) parts.push(`dtype=${activeBatch.dtype}`);

  if (activeBatch.items.length > 1) {
    const avg = activeBatch.avg_seconds_per_image;
    const total = activeBatch.total_elapsed_seconds;
    if (avg != null && total != null) {
      parts.push(t(`${avg}s/skin (${total}s for ${activeBatch.items.length} skins)`, `${avg}s/张（${activeBatch.items.length}张共 ${total}s）`));
    } else if (total != null) {
      parts.push(t(`${total}s for ${activeBatch.items.length} skins`, `${activeBatch.items.length}张共 ${total}s`));
    }
  } else if (activeBatch.total_elapsed_seconds != null) {
    parts.push(`${activeBatch.total_elapsed_seconds}s`);
  }

  activeStats.textContent = parts.join(" · ");
}

function renderBatchStrip(): void {
  batchStrip.replaceChildren();
  if (!activeBatch || activeBatch.items.length <= 1) {
    batchStrip.hidden = true;
    return;
  }
  batchStrip.hidden = false;
  activeBatch.items.forEach((item, index) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "batch-chip";
    if (index === activeVariantIndex && viewMode !== "grid") {
      chip.classList.add("is-active");
    }

    const img = document.createElement("img");
    img.src = item.url;
    img.alt = `Seed ${item.seed ?? index + 1}`;
    img.className = "batch-chip-thumb";

    const label = document.createElement("span");
    label.textContent = item.seed !== null && item.seed !== undefined ? `#${item.seed}` : `#${index + 1}`;

    chip.append(img, label);
    chip.addEventListener("click", () => {
      void focusVariant(index);
    });
    batchStrip.appendChild(chip);
  });
}

async function focusVariant(index: number): Promise<void> {
  if (!activeBatch || !activeBatch.items[index]) return;
  activeVariantIndex = index;
  const item = activeBatch.items[index];
  viewerEmpty.hidden = true;
  atlasImg.src = item.url;
  const model = (previewModelSelect.value === "alex" ? "alex" : "steve") as ModelGeometry;
  await stage.loadSkin(item.url, model);
  stage.setOverlayVisible(overlayToggle.checked);
  setAnchorLink(
    downloadBtn,
    item.url,
    activeBatch.items.length > 1 ? `${activeBatch.batch_id}-${item.file}` : item.file,
  );
  if (viewMode === "grid") {
    applyViewMode("single");
  }
  renderBatchStrip();
  renderActiveMeta();
}

async function selectBatch(batch: SkinBatch, preferGrid = true): Promise<void> {
  activeBatch = batch;
  activeVariantIndex = 0;
  const first = batch.items[0];
  viewerEmpty.hidden = true;
  previewModelSelect.value = batch.model_type;
  atlasImg.src = first.url;
  setAnchorLink(
    downloadBtn,
    first.url,
    batch.items.length > 1 ? `${batch.batch_id}-${first.file}` : first.file,
  );

  await stage.loadSkin(first.url, batch.model_type);
  stage.setOverlayVisible(overlayToggle.checked);

  if (batch.items.length > 1) {
    applyViewMode(preferGrid ? "grid" : "single");
    await groupStage.loadBatch(
      batch,
      {
        modelType: batch.model_type,
        animation: animSelect.value as AnimationMode,
        overlayVisible: overlayToggle.checked,
        autoRotate: rotateToggle.checked,
        paused: viewMode !== "grid",
      },
      (idx) => {
        void focusVariant(idx);
      },
    );
  } else {
    groupStage.clear();
    applyViewMode("single");
  }

  renderBatchStrip();
  renderActiveMeta();
  renderGallery();
}

function renderGallery(): void {
  galleryGrid.replaceChildren();
  if (galleryBatches.length === 0) {
    const empty = document.createElement("p");
    empty.className = "gallery-empty";
    empty.textContent = t("No skins yet", "暂无已生成的皮肤");
    galleryGrid.appendChild(empty);
    return;
  }

  for (const batch of galleryBatches) {
    const isStack = batch.items.length > 1;
    const first = batch.items[0];

    const card = document.createElement("button");
    card.type = "button";
    card.className = "gallery-card";
    if (isStack) card.classList.add("is-stack");
    if (activeBatch && batch.batch_id === activeBatch.batch_id) {
      card.classList.add("is-active");
    }

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "gallery-thumb-wrap";

    const img = document.createElement("img");
    img.className = "gallery-thumb";
    img.src = first.url;
    img.alt = batch.prompt;
    img.loading = "lazy";
    thumbWrap.appendChild(img);

    if (isStack) {
      const badge = document.createElement("span");
      badge.className = "stack-badge";
      badge.textContent = `×${batch.items.length}`;
      thumbWrap.appendChild(badge);
    }

    const meta = document.createElement("div");
    meta.className = "gallery-meta";

    const promptEl = document.createElement("div");
    promptEl.className = "gallery-prompt";
    promptEl.textContent = batch.prompt;

    const subEl = document.createElement("div");
    subEl.className = "gallery-sub";
    const subParts: string[] = [batch.model_type];
    if (isStack) {
      if (batch.avg_seconds_per_image != null) {
        subParts.push(t(`${batch.avg_seconds_per_image}s/skin`, `${batch.avg_seconds_per_image}s/张`));
      } else {
        subParts.push(t(`${batch.items.length} skins`, `${batch.items.length} 张`));
      }
    } else if (first.seed !== null && first.seed !== undefined) {
      subParts.push(`#${first.seed}`);
    }
    subEl.textContent = subParts.join(" · ");

    meta.append(promptEl, subEl);
    card.append(thumbWrap, meta);
    card.addEventListener("click", () => {
      void selectBatch(batch, isStack);
    });
    galleryGrid.appendChild(card);
  }
}

async function refreshStatus(): Promise<void> {
  try {
    const status = await fetchStatus();
    const hw = status.hardware;
    const ready = status.vendor.ready && status.model.ready && status.model.clip_cached;

    statusPill.classList.remove("is-ready", "is-warn", "is-error");
    if (ready) {
      statusPill.classList.add("is-ready");
      statusText.textContent = t(`${hw.device_name} · ${hw.dtype.toUpperCase()} · Ready`, `${hw.device_name} · ${hw.dtype.toUpperCase()} · 就绪`);
    } else if (!status.vendor.ready) {
      statusPill.classList.add("is-error");
      statusText.textContent = t("Upstream code missing", "缺少 vendor 上游代码");
    } else {
      statusPill.classList.add("is-warn");
      statusText.textContent = t("Model or CLIP unavailable (see AI_SETUP_AND_TUNING.md)", "模型或 CLIP 尚未就绪（见 AI_SETUP_AND_TUNING.md）");
    }

    const vramText = hw.vram_gib > 0 ? `${hw.vram_gib} GiB` : t("No dedicated VRAM", "无独立显存");
    const rows: Array<[string, string]> = [
      [t("Device", "计算设备"), `${hw.device_name} (${vramText})`],
      [t("Precision", "精度策略"), `${hw.dtype} (bf16_hw=${hw.bf16_native})`],
      [t("CLIP device", "CLIP 位置"), hw.text_encoder_device],
      [
        t("Model status", "模型状态"),
        status.model_loaded
          ? t("Loaded", "已常驻内存")
          : ready
            ? t("Loads on first generation", "待首次生成加载")
            : t("Missing: ", "缺失: ") + ([...status.vendor.missing, ...status.model.missing].join(", ") || "CLIP cache"),
      ],
    ];
    hwInfo.replaceChildren();
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      hwInfo.append(dt, dd);
    }
    hwNotes.textContent = hw.notes.join(" ");
  } catch (err) {
    statusPill.classList.remove("is-ready", "is-warn");
    statusPill.classList.add("is-error");
    statusText.textContent = t("Cannot connect to server: ", "无法连接后端服务: ") + String(err);
  }
}

let guideZh = "";
function updateGuide() {
  promptGuideText.value = t(englishGuide, guideZh || "无法加载提示词模板，请检查后端服务。");
}

async function refreshPresets(): Promise<void> {
  try {
    const data = await fetchPresets();
    presets = data.presets;
    guideZh = data.prompt_guide;
    updateGuide();
    for (const preset of presets) {
      const opt = document.createElement("option");
      opt.value = preset.id;
      opt.textContent = `[${preset.model_type}] ${preset.label}`;
      presetSelect.appendChild(opt);
    }
  } catch {
    updateGuide();
  }
}

async function refreshGallery(autoSelectFirst = false): Promise<void> {
  try {
    galleryBatches = await fetchGallery();
    renderGallery();
    if (autoSelectFirst && !activeBatch && galleryBatches.length > 0) {
      await selectBatch(galleryBatches[0], galleryBatches[0].items.length > 1);
    }
  } catch {
    // Ignore when running UI preview without backend
  }
}

// Accessible toggletip wiring (Modern Web Guidance tooltip pattern)
batchInfoBtn.setAttribute("aria-expanded", "false");
const popoverProbe = document.createElement("div");
popoverProbe.setAttribute("popover", "hint");
if (popoverProbe.popover !== "hint") {
  document.addEventListener(
    "beforetoggle",
    (event) => {
      const target = event.target as HTMLElement;
      const toggleEvent = event as ToggleEvent;
      if (
        toggleEvent.newState === "open" &&
        target === batchInfoTip &&
        target.getAttribute("popover") === "hint"
      ) {
        target.popover = "auto";
      }
    },
    true,
  );
}

document.addEventListener(
  "toggle",
  (event) => {
    if (event.target === batchInfoTip) {
      batchInfoBtn.setAttribute(
        "aria-expanded",
        String(batchInfoTip.matches(":popover-open")),
      );
    }
  },
  true,
);

if (!("interestForElement" in HTMLButtonElement.prototype)) {
  let closeTimer: number | null = null;
  const openTip = () => {
    if (closeTimer !== null) {
      window.clearTimeout(closeTimer);
      closeTimer = null;
    }
    if (!batchInfoBtn.hidden && !batchInfoTip.matches(":popover-open")) {
      batchInfoTip.showPopover();
    }
  };
  const scheduleClose = () => {
    if (closeTimer !== null) window.clearTimeout(closeTimer);
    closeTimer = window.setTimeout(() => {
      if (batchInfoTip.matches(":popover-open")) {
        batchInfoTip.hidePopover();
      }
    }, 120);
  };
  batchInfoBtn.addEventListener("pointerenter", openTip);
  batchInfoBtn.addEventListener("pointerleave", scheduleClose);
  batchInfoBtn.addEventListener("focus", openTip);
  batchInfoBtn.addEventListener("blur", scheduleClose);
  batchInfoTip.addEventListener("pointerenter", openTip);
  batchInfoTip.addEventListener("pointerleave", scheduleClose);
}

// Form interactions
stepsInput.addEventListener("input", () => {
  stepsValue.textContent = stepsInput.value;
});

cfgInput.addEventListener("input", () => {
  cfgValue.textContent = Number(cfgInput.value).toFixed(1);
});

randomSeedBtn.addEventListener("click", () => {
  seedInput.value = String(randomSeed());
});

batchSelect.addEventListener("change", () => {
  updateBatchInfoVisibility();
});

presetSelect.addEventListener("change", () => {
  const chosen = presets.find((p) => p.id === presetSelect.value);
  if (!chosen) return;
  promptInput.value = chosen.prompt;
  setSelectedModelType(chosen.model_type);
  updateModelMismatchWarning();
});

promptInput.addEventListener("input", () => {
  const detected = detectModelTypeFromPrompt(promptInput.value);
  if (detected && detected !== getSelectedModelType()) {
    setSelectedModelType(detected);
  }
  updateModelMismatchWarning();
});

for (const radio of generateForm.querySelectorAll<HTMLInputElement>(
  'input[name="model_type"]',
)) {
  radio.addEventListener("change", () => {
    if (!radio.checked) return;
    updateModelMismatchWarning();
  });
}

promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (event.isComposing || event.keyCode === 229) return;
    generateForm.requestSubmit();
  }
});

generateForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError(null);

  const prompt = promptInput.value.trim();
  if (!prompt) {
    showError(t("Enter a prompt in English.", "请输入英文 Prompt。"));
    return;
  }

  const parsedSeed = seedInput.value.trim();
  const seed = parsedSeed === "" ? randomSeed() : Math.max(0, Number.parseInt(parsedSeed, 10) || 0);
  if (parsedSeed === "") seedInput.value = String(seed);

  generateBtn.disabled = true;
  progressBox.hidden = false;
  progressBar.value = 0;
  setProgress(() => t("Submitting…", "正在提交任务…"));
  progressElapsed.textContent = "0.0s";

  try {
    await streamGenerate(
      {
        prompt,
        model_type: getSelectedModelType(),
        seed,
        steps: Number.parseInt(stepsInput.value, 10),
        guidance_scale: Number.parseFloat(cfgInput.value),
        num_images: Number.parseInt(batchSelect.value, 10),
      },
      {
        onStatus(phase, message) {
          const phases: Record<string, string> = {
            loading: "Loading model…", encoding: "Encoding prompt…", sampling: "Sampling…",
          };
          setProgress(() => t(phases[phase] ?? "Preparing…", message));
        },
        onProgress(step, totalSteps, percent, elapsedSeconds) {
          progressBar.value = percent;
          progressBar.textContent = `${percent}%`;
          setProgress(() => t(`Sampling ${step} / ${totalSteps} (${percent}%)`, `采样中 ${step} / ${totalSteps} 步 (${percent}%)`));
          progressElapsed.textContent = `${elapsedSeconds.toFixed(1)}s`;
        },
        onDone(batch) {
          progressBar.value = 100;
          const count = batch.items.length;
          setProgress(() => count > 1
              ? t(`Generated ${count} skins (${batch.avg_seconds_per_image ?? 0}s/skin)`, `生成完成（${count} 张，均摊 ${batch.avg_seconds_per_image ?? 0}s/张）`)
              : t("Generated 1 skin", "生成完成（1 张）"));
          progressElapsed.textContent = `${batch.total_elapsed_seconds ?? 0}s`;
          void refreshGallery(false).then(() => selectBatch(batch, count > 1));
          void refreshStatus();
        },
        onError(message) {
          showError(message);
        },
      },
    );
  } catch (err) {
    showError(err instanceof Error ? err.message : String(err));
  } finally {
    generateBtn.disabled = false;
  }
});

// Viewer controls
toggleGridBtn.addEventListener("click", () => {
  if (!activeBatch || activeBatch.items.length <= 1) return;
  applyViewMode(viewMode === "grid" ? "single" : "grid");
  renderBatchStrip();
  renderActiveMeta();
});

toggleAtlasBtn.addEventListener("click", () => {
  if (viewMode === "atlas") {
    applyViewMode(activeBatch && activeBatch.items.length > 1 ? "grid" : "single");
  } else {
    applyViewMode("atlas");
  }
  renderBatchStrip();
  renderActiveMeta();
});

animSelect.addEventListener("change", () => {
  const mode = animSelect.value as AnimationMode;
  stage.setAnimation(mode);
  groupStage.setAnimation(mode);
});

overlayToggle.addEventListener("change", () => {
  stage.setOverlayVisible(overlayToggle.checked);
  groupStage.setOverlayVisible(overlayToggle.checked);
});

rotateToggle.addEventListener("change", () => {
  stage.setAutoRotate(rotateToggle.checked);
  groupStage.setAutoRotate(rotateToggle.checked);
});

previewModelSelect.addEventListener("change", () => {
  const model = previewModelSelect.value as ModelGeometry;
  stage.setModelGeometry(model);
  groupStage.setModelGeometry(model);
});

bgSelect.addEventListener("change", () => {
  applyBackgroundClass(bgSelect.value);
});

resetCameraBtn.addEventListener("click", () => {
  stage.resetCamera();
  groupStage.resetCamera();
});

refreshGalleryBtn.addEventListener("click", () => {
  void refreshGallery(false);
});

// Native modal dialog + light-dismiss fallback when closedby is unsupported
openGuideBtn.addEventListener("click", () => {
  copyFeedback.textContent = "";
  promptGuideDialog.showModal();
});

if (!("closedBy" in HTMLDialogElement.prototype)) {
  promptGuideDialog.addEventListener("click", (event) => {
    if (event.target !== promptGuideDialog) return;
    const rect = promptGuideDialog.getBoundingClientRect();
    const inside =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) promptGuideDialog.close();
  });
}

copyGuideBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(promptGuideText.value);
    copyFeedback.textContent = t("Copied to clipboard", "已复制到剪贴板");
  } catch {
    promptGuideText.select();
    copyFeedback.textContent = t("Press Ctrl+C to copy", "请按 Ctrl+C 复制");
  }
});

let progressText: (() => string) | undefined;
function setProgress(render: () => string) {
  progressText = render;
  progressLabel.textContent = render();
}

initLanguage(() => {
  updateModelMismatchWarning();
  applyViewMode(viewMode);
  renderActiveMeta();
  renderGallery();
  groupStage.updateLanguage();
  updateGuide();
  copyFeedback.textContent = "";
  if (progressText) progressLabel.textContent = progressText();
  void refreshStatus();
});
updateBatchInfoVisibility();
void refreshStatus();
void refreshPresets();
void refreshGallery(true);
