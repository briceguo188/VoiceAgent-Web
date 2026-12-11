# VoiceAgent-Web

基于 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) 进程内桥接插件与流式音视频管道构建的个人实时语音助手服务端，支持桌面/移动端 Web 界面与小智（`xiaozhi-esp32`）硬件终端双端接入。

## 主要能力

- **DSH 原生代理架构**：通过 `dsh-voice-bridge` 进程内 Cordis 插件直接复用 `dsh-agent-loop`，前台使用低延迟对话预设（`voice-foreground`），复杂任务派发至后台高思考影子子代理（`voice-shadow`，支持最多 2 层嵌套）并在空闲时语音汇报。
- **实时语音与声学管线**：
  - 本地 CPU `Silero VAD` + `SenseVoice-Small-Int8`（可选挂接本机 GPU `Qwen3-ASR-0.6B` CUDA Graph 服务）。
  - 可选本地 `Qwen-Audio-Jev` 纯声学过滤（情绪识别、对话参与度判定与退出语音决策）及 `ERes2NetV2` 多人声纹识别。
  - L1 零 LLM 快路径：时间日期、常用城市预热天气、音乐播放控制、硬件音量/亮度控制与退回待机。
- **可插拔流式 TTS**：支持 `Edge-TTS`（免配置兜底）、火山引擎豆包 `Seed-TTS 3.0`（HTTP NDJSON 24 kHz PCM），以及本地 `AnifLive-TTS`（`127.0.0.1:9880`）双流式接口。
- **音乐播放代理**：通过 `music_bridge.py` 复用 `dsh-music-panel` 的 `/music/*` 接口，支持在线搜索、跨源回退、Range 流代理、同步歌词与封面安全代理。
- **会话持久化与记忆沉淀**：对话归服务端管理（`sessions/*.json`），刷新页面或切换终端自动续接；会话归档后延时交由后台代理提炼长期记忆。
- **小智 ESP32 硬件桥接与网页模拟器**：独立局域网端口（默认 `8441`），提供免 MQTT 的 OTA 引导、Opus 60 ms 节拍下行流控、设备 MCP 工具代理、480×480 方屏待机时钟/音乐 UI 以及 `/xiaozhi/sim` 浏览器模拟器（详见 [ESP32-UI.md](ESP32-UI.md)）。
- **默认本地安全边界**：本地 HTTP（`8440`）绑定 `127.0.0.1`；局域网 HTTPS（`8443`）自动生成自签证书并强制 `.lan_token` 令牌鉴权；小智端口（`8441`）使用独立 `.xiaozhi_token` 与可选 `.xiaozhi_devices` MAC 白名单。

## 目录结构

```text
VoiceAgent-Web/
├── server.py                  # 主服务端（HTTP 8440 / HTTPS 8443 + WebSocket 语音主循环）
├── llm_agent.py               # DSH Bridge HTTP/SSE 客户端与模型路由
├── asr_vad.py                 # Silero VAD + SenseVoice CPU / Qwen3-ASR GPU 封装
├── tts_engine.py              # 分句器与多后端流式 TTS（AnifLive / Seed-TTS 3.0 / Edge-TTS）
├── jev_router.py              # Jev 声学分析与 L1 快路径技能
├── speaker_id.py              # ERes2NetV2 多说话人声纹识别
├── music_bridge.py            # 音乐搜索、流代理与封面/歌词桥接
├── conversation_store.py      # 服务端会话持久化与多端去重
├── memory_digest.py           # 归档会话延时记忆提炼
├── xiaozhi_adapter.py         # 小智 ESP32 协议桥接（OTA / WS / Opus / MCP / 控制台）
├── xiaozhi_art.py             # 设备端 128×128 封面缩略图票据代理
├── opus_codec.py              # libopus ctypes 轻量封装
├── dsh-voice-bridge/          # 挂载到 `dsh web` 的进程内 Cordis 插件
├── asr-gpu/                   # 可选：Qwen3-ASR-0.6B GPU CUDA Graph 微服务
├── jev-gpu/                   # 可选：Qwen-Audio-Jev CUDA 服务启动脚本
├── static/                    # WebUI、控制面板与小智 480×480 模拟器前端
├── start-all.ps1              # Windows 一键启动脚本（自动跳过未安装的可选 GPU 服务）
├── start-voice-agent.ps1      # 仅启动主服务脚本
└── open-firewall.ps1          # Windows 防火墙放行脚本（8440/8441/8443）
```

## 快速开始

### 1. 环境准备

- Python 3.11+（推荐在项目根目录创建 `.venv`）
- Node.js + `@deepseek-ai/dsh`（用于运行 `dsh web` 与挂载 `dsh-voice-bridge`）
- 本地 VAD/ASR 模型：下载 Silero VAD（`silero_vad.onnx`）与 SenseVoice int8（`sensevoice/model.int8.onnx`、`sensevoice/tokens.txt`）放到 `./models/sosv-int8/`，或通过环境变量 `SOSV_DIR` 指定路径。
- 如使用小智音乐推送转码，需本机 `PATH` 中有 `ffmpeg`。

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item settings.example.json settings.json
```

### 2. 挂载 `dsh-voice-bridge` 插件

将本仓库的 `dsh-voice-bridge/` 目录作为本地依赖链接到你的 DSH profile（例如 `~/.dsh/profiles/web`），并确保其被加载后启动：

```powershell
dsh web --no-open
```

访问 `http://127.0.0.1:3080/voice-bridge/health` 返回 `{"ok": true, ...}` 即表示桥接就绪。

### 3. 启动服务

```powershell
# 仅启动主服务（默认 HTTP 127.0.0.1:8440 + HTTPS :8443 + 小智 :8441）
.\start-voice-agent.ps1

# 或一键启动 DSH Web + 已安装的可选本地 GPU 服务 + 主服务
.\start-all.ps1
```

首次启动会自动生成：
- 自签 HTTPS 证书（`cert.pem`、`key.pem`、`cert-ips.json`）
- 局域网访问令牌（`.lan_token`）与小智端口令牌（`.xiaozhi_token`）

控制台日志会打印本机访问地址及带 `?token=...` 的局域网链接。

### 4. 可选能力配置

- **豆包 Seed-TTS 3.0**：在 `.env` 中填入 `VOLCENGINE_TTS_API_KEY`，在 WebUI 设置抽屉将 TTS 引擎切为 `Seed-TTS 3.0`。
- **Qwen3-ASR-0.6B GPU 服务**：在 `asr-gpu/` 独立创建含 PyTorch CUDA 与 `qwen-asr` 的 `.venv`，将模型放到 `./models/qwen3-asr-0.6b` 后运行 `asr-gpu/start-qwen3-asr.ps1`。
- **Qwen-Audio-Jev 声学服务**：将 `audiocpp_server.exe` 放到 `jev-gpu/bin/`，GGUF 模型放到 `./models/qwen-audio-jev/` 后运行 `jev-gpu/start-jev-server.ps1`。
- **多人声纹识别**：下载 `3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` 到 `./models/speaker/`，将成员语音样本放到 `./models/speakers/<成员名>/*.wav`。
- **小智设备白名单**：创建 `.xiaozhi_devices`（每行一个设备 MAC 地址），未创建时允许局域网设备引导接入。

## 测试

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_voice_optimizations test_xiaozhi_music_ui test_xiaozhi_standby
```
