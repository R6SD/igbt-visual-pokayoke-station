# DESIGN.md — 晶界智检 IGBT 视觉防呆 HMI 设计规范 (v5.2)

## 1. 开源商用合规清单 (Commercial License Ledger)
- **前端核心框架**：React 19 (MIT) + TypeScript (Apache-2.0) + Vite (MIT)
- **样式与原语**：Tailwind CSS v4 (MIT)、Radix UI (MIT)、shadcn/ui 源码组件 (MIT)、class-variance-authority (Apache-2.0)
- **图标与微动效**：Lucide React (ISC)、Motion (MIT)、@number-flow/react (MIT)、Sonner (MIT)、@formkit/auto-animate (MIT)
- **离线本地打包字体 (SIL OFL 1.1)**：`@fontsource/inter`、`@fontsource/noto-sans-sc`、`@fontsource/jetbrains-mono`

## 2. 美学基准：DaVinci Darkroom × Leica Optics × ISA-101
- **零 AI 味戒律**：禁用蓝紫流光渐变、禁用空洞“待检”常驻胶囊、禁用卡中嵌卡笼框。静态常驻结构保持低视觉噪音（Silent Baseline），高饱和色严格留给实际 **PASS（放行）**、**ALARM（报警闭锁）** 与 **高危硬件告警**。
- **暗房深色主色阶（默认）**：
  - 底板 `--ground`: `#090B0E`
  - 面板 `--surface`: `#101318`
  - 次级表层 `--surface-alt`: `#161A22`
  - 交互悬停 `--surface-hover`: `#1D222D`
  - 光学微分隔线 `--rule`: `rgba(255, 255, 255, 0.07)` / `--rule-strong`: `rgba(255, 255, 255, 0.14)`
  - 焦点交互主色 `--accent`: `#38BDF8`
- **洁净室浅色主色阶（可选）**：`#F1F3F6` / `#FFFFFF` / `#F7F8FA` + `#0F172A` 高对比文字 + `#0284C7` 主色。

## 3. 全局字体与排版铁律 (Windows 工控屏清晰防小字)
- **中英混排栈**：`"Inter", "Noto Sans SC", "HarmonyOS Sans SC", "MiSans", system-ui, sans-serif`
- **等宽数值栈**：`"JetBrains Mono", "Cascadia Mono", Consolas, "Noto Sans SC", monospace` + `font-variant-numeric: tabular-nums`
- **三档绝对字号 & 两档字重**：全站仅允许 `14px`、`16px`、`24px` 与 `400`、`600`（所有 `<small>`、`<code>`、`<kbd>` 强制归一化 `>= 14px`，主要交互控件与标题一律采用 `16px` / `24px`）。

## 4. 信息架构与交互规范
1. **普通操作员独立纯净监看界面**：全屏 16:9 光学实时画面为中心，日常静默不打扰；仅在**放行 / 报警 / C 类防抖确认 / 视野受阻**瞬间弹出底部居中轻量化浮动判定胶囊；禁用普通操作页空格误抓拍，统计数据统一沉淀在工程师后台。
2. **顶栏右上角铃铛通知中心 + 设置入口**：废弃顶栏中央长条，统一收敛为右上角 **🔔 铃铛图标 + 未读角标**（点开悬浮展示系统阻塞联锁/相机/网络/MES/红兔通知）与 **`⚙️ 设置`** 入口（点开验证管理口令解锁后台）。
3. **后台 4 域极简导航 & 监看/画质合一**：`监看`（左 16:9 实时画面常驻，右栏顶部分段切换 `运行统计 | 画质与视野`，带可视细滚动条直达底部） / `模型` / `追溯` / `设置`（权限管理与 0~1.5s 可调 C 类防抖均收口于「安全与权限」）。
