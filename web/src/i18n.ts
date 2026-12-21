const labels: Record<string, string> = {
  "GitHub repositories": "GitHub 仓库",
  "Upstream model: Gepo-MCSkin-Pixel-EDM": "上游模型 Gepo-MCSkin-Pixel-EDM",
  "Checking server…": "正在检测服务状态…",
  "AI prompt guide": "AI 提示词小抄",
  "Generation settings": "生成参数",
  "Examples from the upstream evaluation set": "快速示例（来自上游评估集）",
  "Choose a preset…": "选择一个预设自动填入…",
  "English prompt": "英文 Prompt",
  "Aim for ≤ 77 CLIP tokens": "建议 ≤ 77 CLIP tokens",
  "For raised hats, hair or jackets, add the relevant tags at the end:": "想要立体帽子/头发/外套第二层？在末尾加上",
  "Skin model": "皮肤体型",
  "Steve (4px arms)": "Steve（4px 粗臂）",
  "Alex (3px arms)": "Alex（3px 细臂）",
  "Sampling steps": "采样步数",
  "CFG scale": "引导强度 CFG",
  "Seed": "随机种子（Seed）",
  "Blank for random": "留空随机",
  "Random seed": "随机种子",
  "Generate a random seed": "生成随机种子",
  "Random": "随机",
  "Skins per batch": "一次生成张数",
  "About batch generation": "关于多图并行生成",
  "Skins are generated in parallel with consecutive seeds (seed + 0, seed + 1…). Larger batches can reduce time per skin but use more GPU memory.": "一次生成多张时采用并行批处理，每张使用独立种子（seed+0, seed+1…），单张均摊耗时更低；显存占用会随张数增加。",
  "1 skin": "1 张",
  "2 skins": "2 张",
  "3 skins": "3 张",
  "4 skins": "4 张",
  "Generate skin": "生成皮肤",
  "Preparing…": "准备中…",
  "Hardware and inference": "硬件与运行策略",
  "Device": "计算设备",
  "Checking…": "检测中…",
  "Precision": "精度策略",
  "CLIP device": "CLIP 位置",
  "Model status": "模型状态",
  "Live 3D preview": "3D 实时预览",
  "Show all": "整组同屏",
  "View 64×64 texture": "查看 64×64 展开图",
  "Download PNG": "下载 PNG",
  "Generate a skin or select one from the gallery to preview it here.": "生成或从下方画廊选择一张皮肤进行 3D 预览",
  "Drag to rotate · Scroll to zoom": "左键拖拽旋转 · 滚轮缩放",
  "Minecraft 64×64 skin texture": "Minecraft 64x64 皮肤展开图",
  "Skins in this batch": "本组皮肤列表",
  "3D preview controls": "3D 预览控制",
  "Animation": "动作",
  "Idle": "待机",
  "Walk": "走路",
  "Run": "跑步",
  "Still": "静止",
  "Outer layer": "第二层 Overlay",
  "Auto-rotate": "自动旋转",
  "Preview model": "预览骨架",
  "Background": "背景",
  "Checkerboard": "棋盘格",
  "Dark": "深色",
  "Light": "浅色",
  "Reset view": "重置视角",
  "Gallery": "历史画廊",
  "Refresh": "刷新",
  "No skins yet": "暂无已生成的皮肤",
  "Close dialog": "关闭弹窗",
  "Close": "关闭",
  "Copy this template into an AI assistant and append your character description to get an English prompt in the format the model expects.": "复制下面这段说明发给任意现代大模型，并在最后补上你的中文角色描述，即可得到贴合本模型训练格式的英文 Prompt。",
  "AI prompt template": "AI 提示词模板内容",
  "Copy template": "一键复制模板",
  "to generate.": "生成。",
  "Native 64×64 RGBA Minecraft Skin Studio": "原生 64×64 RGBA Minecraft 皮肤工作台",
  "System default": "跟随系统",
  ". Press": "。快捷键"
};

const key = "gepo.language";
const selector = document.querySelector<HTMLSelectElement>("#language")!;
try {
  const saved = localStorage.getItem(key);
  if (saved === "en" || saved === "zh-CN") selector.value = saved;
} catch { /* Storage can be blocked. */ }

export function preferredLanguage(languages: readonly string[]) {
  for (const tag of languages) {
    const base = tag.toLowerCase().split("-")[0];
    if (base === "zh") return "zh-CN";
    if (base === "en") return "en";
  }
  return "en";
}

export function t(en: string, zh: string): string {
  return document.documentElement.lang === "zh-CN" ? zh : en;
}

// Bind the original UI once, before prompts and gallery content are inserted.
export function initLanguage(refresh: () => void) {
  const bindings: (() => void)[] = [];
  function bind(node: Text | Attr) {
    const original = node.nodeValue ?? "";
    const label = original.trim();
    if (Object.hasOwn(labels, label)) {
      bindings.push(() => {
        node.nodeValue = original.replace(label, t(label, labels[label]));
      });
    }
  }
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) bind(walker.currentNode as Text);
  for (const el of document.querySelectorAll("[aria-label],[placeholder],[title],[alt]")) {
    for (const attr of el.attributes) bind(attr);
  }

  function apply() {
    document.documentElement.lang = selector.value === "auto"
      ? preferredLanguage(navigator.languages.length ? navigator.languages : [navigator.language])
      : selector.value;
    bindings.forEach(update => update());
  }
  apply();
  selector.addEventListener("change", () => {
    try { localStorage.setItem(key, selector.value); } catch { /* Session only. */ }
    apply();
    refresh();
  });
  window.addEventListener("languagechange", () => {
    if (selector.value === "auto") {
      apply();
      refresh();
    }
  });
}

export const englishGuide = `Rewrite my character description as an English prompt for Gepo-MCSkin-Pixel-EDM, a Minecraft 64×64 RGBA skin model.

Output one line of comma-separated English tags, without quotes, explanations or Markdown.
1. Start with "Minecraft skin, steve model," for 4px arms or "Minecraft skin, alex model," for 3px arms.
2. Stay within 77 CLIP ViT-L/14 tokens. Use concise phrases.
3. Describe visible traits in order: character, hair, eyes, skin tone, top or jacket, pants or skirt, footwear, accessories, style.
4. For raised details like hats, hair, armor or sleeves, append the relevant tags: head overlay, body overlay, arm overlay, leg overlay, hair overlay.

Example:
Minecraft skin, alex model, female, witch, dark purple hair, green eyes, black dress, pointed hat, head overlay, hair overlay

My character description:
`;
