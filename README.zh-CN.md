# comfyui-blindbox-draft

**[English](README.md)** | **简体中文**

面向 ComfyUI + **Anima（28-block）** 的本地 **Midjourney 风格盲盒草图模式（Blind-Box Draft Mode）**自定义节点包——支持**真多提示词 GPU 合批（`micro_batch=4`）**、**单旋钮 `0–100` 混沌度发散**、**四类 LoRA 分组合批**、**与参数解耦的独立 32 格全屏渐进预览墙**，以及**严格还原 / 创意再演绎双意图高清重绘**。

## 实测性能（RTX 5080 16 GB，ComfyUI v0.46.0）

| 场景 | 配置 | 耗时 | 峰值显存 | 说明 |
|---|---|---:|---:|---|
| **32 格盲盒预览墙（`auto_fast_wall`）** | `576×768`，6 步，CFG 1.0，`micro_batch=4`，8 个不同画风 LoRA（冷缓存，`lighttaew2_1` 原生 `TAEHV` 预览） | **24.69 s**（`0.77 s/张`） | **7.5–8.1 GB**（`46–51%`） | 第 2/4 步糊→清渐进出图；选中进高清还原时自动从落盘 `latent_*.pt` 走完整 VAE 无损解码 |
| **16 格锁角色换画风对决** | `512×640`，8 步，1 个锁定角色 LoRA + 4 组随机画风 LoRA | **12.34 s**（`0.77 s/张`） | **约 7.5 GB** | `bypass` 模式热挂 LoRA，底座权重零漂移（`0.0` MAE） |
| **严格高清重绘（`strict_quality`）** | `896×1152`，22 步，CFG 4.0，`denoise 0.48` | **约 6.5 s** | **约 8.5 GB** | 紧锁草图构图、姿势与五官细节 |
| **创意再演绎 2× 变体（`creative_reimagine`）** | `896×1152`，2 变体，`denoise 0.62`，采完再统一 `vae.decode` | **29.45 s**（`2.79 it/s`） | **约 9.2 GB** | 全变体先驻留显存采样，避免 UNET↔VAE 反复换出 |

> 可选极速预览解码器：将 Apache-2.0 协议的 [`lighttaew2_1.safetensors`](https://huggingface.co/lightx2v/Autoencoders)（约 45 MB）放入 `ComfyUI/models/vae_approx/` 即可自动启用；未放置时 `auto_fast_wall` 会自动回退为完整 VAE 分块解码。

## 节点组成（`BlindBox Draft`）

1. **`BlindBoxLoRARack`**：自动扫描所有 ComfyUI `loras` 根目录或读取策展 JSON，按 `style` / `character` / `concept_action` / `outfit` 四角色分池；默认 **fail-closed `sfw_only`**，强制校验磁盘 safetensors 文件头 **28-block 架构一致**。
2. **`BlindBoxPromptDeck`**：纯 Python（`< 5 ms`）确定性 `0–100` 盲盒发牌器，内置五维视觉分层、最远点排斥、N/R/SR/SSR 稀有度与 Wildcard 保底，提供 4 把独立槽位锁（`style`、`character`、`outfit`、`scene`）与发牌前空池报错拦截。
3. **`AnimaMultiPromptBatchDraft`**：精简参数采样节点（`380×380`），单次前向合批 4 条完全不同的提示词（`[B, 512, 1024]`），按 LoRA 分组热切并用内存工作集缓存防重复读盘；每批原子落盘 `card_XX.png` + `latent_XX.pt` + `manifest.json`，中途点 **Abort** 已出完的格仍可直接选中高清化。
4. **`BlindBoxPreviewWall`**：与采样参数完全解耦的纯画布 32 格渐进预览墙（默认 `1200×880`，零参数滑条），支持 **`8 / 6 / 4 cols`** 密度切换、**一键全屏（`⛶ Fullscreen`，`Esc` 退出）**严格 `3:4` 不裁切纵向画廊、双击 / `🔍` 看全图与提示词 DNA、单击多选自动同步下游 `DraftPickAndEnhance` 以及实时 **Abort**。
5. **`DraftPickAndEnhance`**：自动同步勾选格号，支持内存 `bundle` 或中断后 `run_id_fallback` 断点接力，覆盖 `strict_quality`、`strict_turbo`、`creative_reimagine`（1–4 变体 + ComfyUI 原生 Hook 分段角色 LoRA `0% → 65%`）以及可选零依赖 `STEPPE_UPSCALER`（`steppe_instant_2x`）。

## 示例工作流

- `workflows/01_anima_blindbox_32_draft_and_enhance.ui.json`（及 `.api.json`）：9 节点解耦 32 格盲盒预览墙 + 严格/创意双档高清还原。
- `workflows/02_anima_char_lock_style_lora_showdown.ui.json`（及 `.api.json`）：锁定角色 + 8 组画风 LoRA 对决 + Hook 分段重绘。

示例工作流里的模型文件名均为占位符，导入后在加载节点中替换为本地 Anima 权重即可。

## 安装

将本仓库克隆或复制到 `ComfyUI/custom_nodes/comfyui-blindbox-draft` 并重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-blindbox-draft.git
```

无需安装 ComfyUI 自带（`torch`、`numpy`、`Pillow`）之外的额外 Python 依赖；前端预览墙（`web/blindbox_wall.js`）为零构建原生 ES 模块。

## 无头 / Agent CLI

```bash
# 纯 Python 干跑 32 格盲盒发牌方案（不占 GPU）
python3 scripts/draft_cli.py deal --prompt "1girl, rooftop sunset" --chaos 65 --count 32

# 提交 ComfyUI 跑 32 格草图并生成带序号的联系表
python3 scripts/draft_cli.py draft --prompt "1girl, rooftop sunset" --chaos 65 --count 32 --out ./draft_run

# 对选中编号做高清还原（支持中断后按 run_id 恢复）
python3 scripts/draft_cli.py enhance --run-id bb_20261126_031500_a1b2c3 --pick "3,17" --mode strict_quality --out ./enhanced
```

## 测试

```bash
./check
```

运行完整 `pytest` 单元测试与 `node --check web/blindbox_wall.js` 前端语法校验。

## 许可证

Apache License 2.0 — 见 [LICENSE](LICENSE)。
