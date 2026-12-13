# VoiceAgent-Web

基于 DeepSeek Harness (`@deepseek-ai/dsh`) 进程内桥接插件与流式音频管线构建的个人实时语音助手服务端，支持桌面/移动端 Web 工作台与小智（`xiaozhi-esp32`）硬件终端双端接入。

**斐讯 R1** 可通过[独立的 Android 客户端和语音网关](r1/README.md)接入。先在音箱本地测「你好小智」「小智小智」，再按需开启语音对话。支持尝试系统四麦阵列、调节唤醒灵敏度和播放中打断。

启用 R1 专用 DSH 后，可按声纹管理[记忆](r1/VOICE_MEMORY.md)、[闹钟与定时任务](r1/SCHEDULES.md)，查看自己的后台会话。新版客户端支持[夜间自动熄灯](r1/RING.md)。

## 主要能力

- **DSH 原生代理架构**：通过 `dsh-voice-bridge` 进程内 Cordis 插件直接复用 `dsh-agent-loop`，前台使用低延迟对话预设（`voice-foreground`），复杂任务派发至后台高思考影子子代理（`voice-shadow`，支持最多 2 层嵌套）并在空闲时语音汇报。
- **实时语音与声学管线**：
  - 本地 CPU `Silero VAD` + `SenseVoice-Small-Int8`（可选挂接本机 GPU `Qwen3-ASR-0.6B` CUDA Graph 服务）。
  - 可选本地 `Qwen-Audio-Jev` 纯声学过滤（情绪识别、对话参与度判定与退出语音决策）及 `ERes2NetV2` 多人声纹识别（Bring Your Own Models）。
  - L1 零 LLM 快路径：时间日期、常用城市预热天气、音乐播放控制、硬件音量/亮度控制与退回待机。
- **可插拔流式 TTS**：支持 `Edge-TTS`（免费在线兜底）、火山引擎豆包 `Seed-TTS 3.0`（HTTP NDJSON 24 kHz PCM），以及本地 `AnifLive-TTS`（`127.0.0.1:9880`，需自行部署）双流式接口。
- **音乐播放代理**：通过 `music_bridge.py` 复用本机 `dsh-music-panel` 的 `/music/*` 接口，支持在线搜索、Range 流代理、同步歌词与带 SSRF 校验的封面代理。未指定平台时优先 QQ 音乐，网页和 ESP32 的在线探测与取流默认请求极高（high，320 档）。指定平台优先；搜索或取流可传 quality=standard/high/lossless/hires。实际音质、试听与可播放范围以平台及账号授权为准。第三方音乐面板独立播放时仍使用它自己的设置。
- **会话持久化与记忆沉淀**：对话归服务端管理（`sessions/*.json`），刷新页面或切换终端自动续接；会话归档后延时交由后台代理提炼长期记忆。
- **小智 ESP32 硬件桥接与网页模拟器**：独立局域网端口（默认 `8441`），提供免 MQTT 的 OTA 引导、Opus 60 ms 节拍下行流控、设备 MCP 工具代理、480×480 方屏待机时钟/音乐 UI 以及 `/xiaozhi/sim` 浏览器模拟器（详见 [ESP32-UI.md](ESP32-UI.md)）。
- **本地安全边界**：
  - 本地 HTTP（`8440`）仅绑定 `127.0.0.1`，并校验回环 `Host` 与同源 `Origin` 防御 DNS 重绑定。
  - 局域网 HTTPS（`8443`）自动生成自签证书并强制 `.lan_token` 令牌鉴权（不打印明文令牌至日志）。
  - 小智端口（`8441`）使用独立 `.xiaozhi_token`，硬件 OTA 与 WebSocket 均默认拒绝未列入 `.xiaozhi_devices` 白名单的设备（跨端口不暴露主 WebUI 令牌）。

## 目录结构

```text
VoiceAgent-Web/
├── server.py                    # 主服务端（HTTP 8440 / HTTPS 8443 + WebSocket 语音主循环）
├── llm_agent.py                 # DSH Bridge HTTP/SSE 客户端与模型路由
├── asr_vad.py                   # Silero VAD + SenseVoice CPU / Qwen3-ASR GPU 封装
├── tts_engine.py                # 分句器与多后端流式 TTS（AnifLive / Seed-TTS 3.0 / Edge-TTS）
├── jev_router.py                # Jev 声学分析与 L1 快路径技能
├── speaker_id.py                # ERes2NetV2 多说话人声纹识别
├── music_bridge.py              # 音乐搜索、流代理与封面/歌词桥接
├── conversation_store.py        # 服务端会话持久化与多端去重
├── memory_digest.py             # 归档会话延时记忆提炼
├── xiaozhi_adapter.py           # 小智 ESP32 协议桥接（OTA / WS / Opus / MCP / 控制台）
├── xiaozhi_art.py               # 设备端 128×128 封面缩略图票据代理
├── opus_codec.py                # libopus ctypes 轻量封装
├── dsh-voice-bridge/            # 挂载到 `dsh web` 的进程内 Cordis 插件
├── asr-gpu/                     # 可选：Qwen3-ASR-0.6B GPU CUDA Graph 微服务
├── jev-gpu/                     # 可选：Qwen-Audio-Jev CUDA 服务启动脚本
├── r1/                         # 可选：斐讯 R1 采音、唤醒、配对与独立 WSS 语音网关
├── static/                      # WebUI、控制面板与小智 480×480 模拟器前端
├── test_voice_optimizations.py  # 语音路由、并发去重与小智退出/打断单测
├── test_xiaozhi_music_ui.py     # 小智音乐流与封面代理单测
├── test_xiaozhi_standby.py      # 小智待机时钟与模拟器端到端单测
├── start-all.ps1                # Windows 一键启动脚本（自动跳过未安装的可选 GPU 服务）
├── start-voice-agent.ps1        # 仅启动主服务脚本
└── open-firewall.ps1            # Windows 防火墙放行脚本（仅 Private/LocalSubnet 8443/8441）
```

## 快速开始

### 1. 环境与依赖

- Python 3.11+
- Node.js >= 22.3 + `@deepseek-ai/dsh`（需先完成 DSH 登录或配置 `deepseek-official` 模型凭据）
- 如使用小智音乐推送转码，需本机 `PATH` 中有 `ffmpeg`

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item settings.example.json settings.json
```

> 说明：`settings.example.json` 默认为 **CPU 安全档**（`edge` TTS + `sensevoice-cpu` ASR，关闭本地 GPU 依赖），`server.py` 启动时会自动加载同目录 `.env`（不覆盖已有环境变量）。

### 2. 下载基础本地 VAD / ASR 模型（冷启动必需）

本仓库不包含模型权重。请从 `sherpa-onnx` 官方发布页获取以下文件放到 `./models/sosv-int8/`（或通过 `.env` 的 `SOSV_DIR` 指定目录）：

- Silero VAD：`silero_vad.onnx`（来源：[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)）
- SenseVoice Small Int8：`sensevoice/model.int8.onnx` 与 `sensevoice/tokens.txt`（来源：[k2-fsa/sherpa-onnx ASR models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)）

### 3. 挂载 `dsh-voice-bridge` 插件并启动 DSH

将本仓库的 `dsh-voice-bridge/` 目录作为本地依赖链接到你的 DSH `web` profile（例如 `~/.dsh/profiles/web`），然后启动：

```powershell
dsh web --no-open
```

访问 `http://127.0.0.1:3080/voice-bridge/health` 返回 `{"ok": true, ...}` 即表示桥接就绪。

### 4. 启动服务与局域网放行

```powershell
# 仅启动主服务（默认 HTTP 127.0.0.1:8440 + HTTPS :8443 + 小智 :8441）
.\start-voice-agent.ps1

# 或一键启动 DSH Web + 已安装的可选本地 GPU 服务 + 主服务
.\start-all.ps1
```

如需局域网手机或 ESP32 访问，请在**管理员权限 PowerShell** 运行 `.\open-firewall.ps1`（仅对 `Private` 网络 `LocalSubnet` 放行 8443 与 8441）：
- 局域网 WebUI 令牌保存在 `.lan_token`
- 小智端口令牌保存在 `.xiaozhi_token`
- 接入 ESP32 硬件前，请创建 `.xiaozhi_devices`（每行一个设备 MAC 地址）；未配置时硬件 OTA 与 WebSocket 连接默认拒绝（仅测试环境可通过 `VOICE_AGENT_XIAOZHI_ALLOW_ANY=1` 放宽）

### 5. 可选能力（Bring Your Own Services / Models）

- **豆包 Seed-TTS 3.0**：在 `.env` 填入 `VOLCENGINE_TTS_API_KEY`，在设置抽屉切换 TTS 为 `Seed-TTS 3.0`。
- **本地 AnifLive-TTS**：本仓库不包含其装机脚本与权重；若本机已在 `127.0.0.1:9880` 运行兼容流式接口，可直接选用。
- **Qwen3-ASR-0.6B GPU 服务**：在 `asr-gpu/` 独立创建含 PyTorch CUDA 与 `qwen-asr` 的 `.venv`，从 [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) 下载模型到 `./models/qwen3-asr-0.6b` 后运行 `asr-gpu/start-qwen3-asr.ps1`。
- **Qwen-Audio-Jev 声学服务**：自备 `audiocpp_server.exe` 放到 `jev-gpu/bin/` 与 GGUF 权重放到 `./models/qwen-audio-jev/` 后运行 `jev-gpu/start-jev-server.ps1`。
- **多人声纹识别**：从 `sherpa-onnx` speaker-recognition 发布页下载 `3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` 放到 `./models/speaker/`，成员样本放到 `./models/speakers/<成员名>/*.wav`。

## 测试

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_voice_optimizations test_xiaozhi_music_ui test_xiaozhi_standby test_r1_gateway
```

## 第三方组件与许可

本仓库不包含以下第三方模型权重或二进制，使用时请遵守各自上游许可证：

| 组件 / 协议 | 上游来源 | 许可 / 说明 |
|---|---|---|
| Silero VAD / sherpa-onnx | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 / MIT |
| SenseVoice-Small | [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) | FunAudioLLM Model License |
| Qwen3-ASR-0.6B / qwen-asr | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) | Apache-2.0 |
| 3D-Speaker ERes2NetV2 | [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) | Apache-2.0 |
| Xiaozhi ESP32 协议参考 | [78/xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) | MIT |
| Open-Meteo 天气 API | [open-meteo.com](https://open-meteo.com/) | 非商业免费使用需遵守其条款 |

## 安全与合规声明

- **本地出网服务说明**：天气查询会将查询地点的经纬度发送至 Open-Meteo；默认兜底 `Edge-TTS` 调用微软在线朗读接口（非官方稳定 SLA）；语音/视觉对话与屏幕截图（当用户触发“看屏幕”或点击截屏按钮时）会将音频文本或当前桌面图像发送至用户自行配置的 LLM 服务商。
- **音乐桥接声明**：`music_bridge.py` 仅转发用户本机已登录的 `dsh-music-panel` 能力，本仓库不提供任何第三方音乐平台的账号、Cookie 或 DRM/付费绕过手段；使用者应自行遵守各平台服务条款与版权法规。
- **个人隐私与部署建议**：本服务默认设计用于可信家庭/私有局域网，请勿将 8443/8441 端口直接暴露至公网。

## License

本项目采用 [MIT License](LICENSE) 开源。
