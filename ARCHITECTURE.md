# photo-selector 架构说明

## 目标

photo-selector 是一个本地运行的摄影选片工具。它把“批量照片分析”和“人工最终裁决”分开：后端负责扫描、评分、分组、AI 建议和状态持久化，前端负责清晰展示差异并让用户快速做决定。

## 分层

```text
app.py
  Flask 路由、API 入参校验、静态页面、图片读取接口

backend/
  pipeline.py    任务流水线、初筛、分组、移动文件、撤销和水印任务
  state.py       SessionState / GroupState / JobState / WatermarkJobState
  runtime.py     当前进程内的 SESSION / JOB / WATERMARK_JOB 单例
  utils.py       路径、日志、运行时选择和 Ark key 兼容工具

pic_selecter/
  grouper.py     文件扫描、RAW/JPG 配对、相似度分组
  quality.py     基础画质、人脸、曝光和美学指标
  vision.py      DINOv2、InsightFace、ONNX/CUDA 运行时
  clustering.py  多信号聚类
  llm_judge.py   Ollama / Ark 模型列表、判图、专家评审、两图对比
  watermark.py   相机品牌水印预览与批量导出

static/
  index.html     页面结构
  app.js         前端状态机、API 调用、擂台交互、缩放和水印 UI
  style.css      视觉系统和响应式布局
```

## 运行状态

核心状态写入照片文件夹下的 `_pic_selecter/.pic_selecter_state.json`，以便长任务中断后恢复。主要结构：

- `SessionState`：一次选片会话，包含文件夹、模式、分组、元数据、初筛结果、撤销栈和偏好信号。
- `GroupState`：一个相似组的擂台状态，包含 `left`、`right`、`pending`、`winner`、`losers`、`extra_winners`。
- `JobState`：后台扫描/分析任务状态。
- `WatermarkJobState`：批量水印任务状态。

## AI 链路

本地默认链路：

```text
照片
  -> 基础工具分析
  -> qwen3-vl:8b 视觉观察
  -> qwen3:14b 文本推理
  -> 初筛建议 / 组内排序 / 擂台提示
```

关键约束：

- Ollama 请求统一走 `/api/chat`，`stream:false`、`think:false`、`keep_alive:-1`。
- Qwen 输出统一经过 `_strip_thinking_text()`，不能把 `<think>` 或 hidden thinking 展示给用户。
- 两图深度对比使用对比专用压缩上限：默认长边 768px、单图 320KB、输出 320 token。
- 如果对比接口传入文本模型，会回退到默认视觉模型 `qwen3-vl:8b`。

## 图片和 RAW

扫描时按 stem 绑定 JPG/HEIC 与 RAW：

- 有 JPG/HEIC 时，它是 primary，RAW 是 companion。
- 纯 RAW 会通过 `rawpy` 或内嵌预览解码。
- 移动到 `winners/` 或 `waste/` 时，primary 和 companions 一起移动。
- `has_raw=True` 会进入 LLM prompt，让模型把可后期修复的曝光/白平衡问题当作可修复项，而不是直接死判。

## 主要 API

- `POST /api/start`：启动扫描和分析任务。
- `GET /api/status`：读取当前任务/会话状态。
- `GET /api/group`：读取当前擂台组。
- `POST /api/choose`：选左、选右、都留、都弃。
- `POST /api/kick`：单独踢掉某一侧。
- `POST /api/undo`：撤销上一步。
- `POST /api/compare_images`：当前会话文件夹内两张图的 AI 深度对比。
- `GET /api/image`：缩略/预览图。
- `GET /api/image_original`：原图查看。
- `POST /api/watermark/*`：水印预览、批量导出、状态和取消。

`/api/compare_images` 会校验路径必须在当前 session folder 内，避免前端传入任意本机路径。

## 前端状态机

视图顺序：

```text
landing -> processing -> prescreen -> preview -> arena -> done
```

`static/app.js` 只维护当前浏览器状态，最终权威状态来自后端 session。擂台页规则：

- 图片点击只缩放。
- 选片只通过按钮或键盘触发。
- AI 对比结果是悬浮面板，不参与主布局高度计算。
- 对比请求有序号保护，切换组后旧请求返回不会覆盖新组。

## 兼容边界

Ark、`tycoon` 命名和部分旧样式仍存在，因为后端、模型选择和测试仍引用它们。当前主流程是本地 Ollama-first；兼容代码不应暴露为默认入口，除非明确恢复云端模型模式。

## 验证要求

改动后至少运行：

```powershell
python -m py_compile app.py backend\pipeline.py backend\runtime.py backend\state.py backend\utils.py pic_selecter\llm_judge.py pic_selecter\grouper.py pic_selecter\quality.py pic_selecter\vision.py scripts\launcher.py
node --check static\app.js
python -m pytest tests -q
```
