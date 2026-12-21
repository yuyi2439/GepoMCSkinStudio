import { t } from "./i18n";
import {
  IdleAnimation,
  RunningAnimation,
  SkinViewer,
  WalkingAnimation,
  type PlayerAnimation,
} from "skinview3d";
import type { SkinBatch } from "./api";

export type AnimationMode = "idle" | "walk" | "run" | "none";
export type ModelGeometry = "steve" | "alex";

function createAnimation(mode: AnimationMode): PlayerAnimation | null {
  if (mode === "idle") return new IdleAnimation();
  if (mode === "walk") return new WalkingAnimation();
  if (mode === "run") return new RunningAnimation();
  return null;
}

export class SkinStageController {
  private readonly viewer: SkinViewer;
  private readonly resizeObserver: ResizeObserver;
  private currentUrl: string | null = null;

  constructor(canvas: HTMLCanvasElement, container: HTMLElement) {
    const width = Math.max(240, container.clientWidth);
    const height = Math.max(240, container.clientHeight);
    this.viewer = new SkinViewer({
      canvas,
      width,
      height,
      zoom: 0.78,
      animation: new IdleAnimation(),
    });
    this.viewer.autoRotate = false;
    this.viewer.autoRotateSpeed = 0.65;

    this.resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        this.viewer.setSize(w, h);
      }
    });
    this.resizeObserver.observe(container);
  }

  async loadSkin(url: string, modelType: ModelGeometry): Promise<void> {
    this.currentUrl = url;
    await this.viewer.loadSkin(url, {
      model: modelType === "alex" ? "slim" : "default",
    });
  }

  setModelGeometry(modelType: ModelGeometry): void {
    this.viewer.playerObject.skin.modelType =
      modelType === "alex" ? "slim" : "default";
    if (this.currentUrl) {
      void this.viewer.loadSkin(this.currentUrl, {
        model: modelType === "alex" ? "slim" : "default",
      });
    }
  }

  setOverlayVisible(visible: boolean): void {
    this.viewer.playerObject.skin.setOuterLayerVisible(visible);
  }

  setAutoRotate(enabled: boolean): void {
    this.viewer.autoRotate = enabled;
  }

  setAnimation(mode: AnimationMode): void {
    this.viewer.animation = createAnimation(mode);
  }

  setPaused(paused: boolean): void {
    this.viewer.renderPaused = paused;
  }

  resetCamera(): void {
    this.viewer.resetCameraPose();
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    this.viewer.dispose();
  }
}

export interface GroupStageOptions {
  modelType: ModelGeometry;
  animation: AnimationMode;
  overlayVisible: boolean;
  autoRotate: boolean;
  paused: boolean;
}

export class GroupStageController {
  updateLanguage(): void {
    for (const button of document.querySelectorAll(".grid-tile-actions button")) {
      button.textContent = t("View", "单看");
    }
    for (const link of document.querySelectorAll(".grid-tile-actions a")) {
      link.textContent = t("Download", "下载");
    }
  }

  private readonly container: HTMLElement;
  private viewers: SkinViewer[] = [];
  private observers: ResizeObserver[] = [];

  constructor(container: HTMLElement) {
    this.container = container;
  }

  async loadBatch(
    batch: SkinBatch,
    options: GroupStageOptions,
    onFocusVariant: (index: number) => void,
  ): Promise<void> {
    this.clear();
    this.container.classList.toggle("is-pair", batch.items.length === 2);

    const tasks: Array<Promise<void>> = [];
    batch.items.forEach((item, index) => {
      const tile = document.createElement("div");
      tile.className = "grid-tile";

      const canvasWrap = document.createElement("div");
      canvasWrap.className = "grid-tile-canvas";

      const canvas = document.createElement("canvas");
      canvasWrap.appendChild(canvas);

      const bar = document.createElement("div");
      bar.className = "grid-tile-bar";

      const seedLabel = document.createElement("span");
      seedLabel.className = "grid-tile-seed";
      seedLabel.textContent = item.seed !== null && item.seed !== undefined ? `#${item.seed}` : `#${index + 1}`;

      const actions = document.createElement("div");
      actions.className = "grid-tile-actions";

      const focusBtn = document.createElement("button");
      focusBtn.type = "button";
      focusBtn.className = "btn btn-secondary btn-xs";
      focusBtn.textContent = t("View", "单看");
      focusBtn.addEventListener("click", () => onFocusVariant(index));

      const dlLink = document.createElement("a");
      dlLink.className = "btn btn-primary btn-xs";
      dlLink.href = item.url;
      dlLink.download = `${batch.batch_id}-${item.file}`;
      dlLink.textContent = t("Download", "下载");

      actions.append(focusBtn, dlLink);
      bar.append(seedLabel, actions);
      tile.append(canvasWrap, bar);
      this.container.appendChild(tile);

      const w = Math.max(120, canvasWrap.clientWidth || 260);
      const h = Math.max(120, canvasWrap.clientHeight || 200);
      const viewer = new SkinViewer({
        canvas,
        width: w,
        height: h,
        zoom: 0.78,
        animation: createAnimation(options.animation) ?? undefined,
        renderPaused: options.paused,
      });
      viewer.autoRotate = options.autoRotate;
      viewer.autoRotateSpeed = 0.65;
      viewer.playerObject.skin.setOuterLayerVisible(options.overlayVisible);
      this.viewers.push(viewer);

      const ro = new ResizeObserver(() => {
        const nw = canvasWrap.clientWidth;
        const nh = canvasWrap.clientHeight;
        if (nw > 0 && nh > 0 && !viewer.disposed) {
          viewer.setSize(nw, nh);
        }
      });
      ro.observe(canvasWrap);
      this.observers.push(ro);

      tasks.push(
        viewer.loadSkin(item.url, {
          model: options.modelType === "alex" ? "slim" : "default",
        }),
      );
    });

    await Promise.all(tasks);
  }

  setModelGeometry(modelType: ModelGeometry): void {
    const slim = modelType === "alex" ? "slim" : "default";
    for (const v of this.viewers) {
      if (!v.disposed) v.playerObject.skin.modelType = slim;
    }
  }

  setOverlayVisible(visible: boolean): void {
    for (const v of this.viewers) {
      if (!v.disposed) v.playerObject.skin.setOuterLayerVisible(visible);
    }
  }

  setAutoRotate(enabled: boolean): void {
    for (const v of this.viewers) {
      if (!v.disposed) v.autoRotate = enabled;
    }
  }

  setAnimation(mode: AnimationMode): void {
    for (const v of this.viewers) {
      if (!v.disposed) v.animation = createAnimation(mode);
    }
  }

  setPaused(paused: boolean): void {
    for (const v of this.viewers) {
      if (!v.disposed) v.renderPaused = paused;
    }
  }

  resetCamera(): void {
    for (const v of this.viewers) {
      if (!v.disposed) v.resetCameraPose();
    }
  }

  clear(): void {
    for (const ro of this.observers) ro.disconnect();
    this.observers = [];
    for (const v of this.viewers) {
      if (!v.disposed) v.dispose();
    }
    this.viewers = [];
    this.container.replaceChildren();
  }

  dispose(): void {
    this.clear();
  }
}
