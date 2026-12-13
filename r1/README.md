# 斐讯 R1：先听见，再唤醒

音箱本地检测「你好小智」和「小智小智」。先用检测模式比较近讲、远讲和背景声下的表现，确认拾音正常后，再开语音对话。

这是 VoiceAgent-Web 的可选模块。它复用项目的语音检测、转写和合成组件，独立运行在 `8445`。原有网站和 ESP32 的启动方式不变。默认不启用 DSH。另可选择[按声纹使用独立的 DSH 助手](VOICE_MEMORY.md)，不继承桌面工具和账号权限。


[设置闹钟、定时任务和查询后台记录](SCHEDULES.md) · [管理夜间彩灯](RING.md)

## 四麦如何工作

| 网关状态 | 当前的拾音路径 |
| --- | --- |
| `4mic-aec` | 系统四麦库已初始化，已读到首个非零信号。应用接收的是**处理后的双通道**，只取第一路 16 kHz、16 位单声道做唤醒和转写。没有导出四路原始录音。 |
| `sw-aec` | Android `AudioRecord` 拾音。播报时用本机输出作参考，压低与回放高度相关的声音，减少音箱唤醒自己。 |
| `waiting` | 尚未取得有效音频。检查麦克风权限、其他应用是否占用以及固件兼容性。 |
| `wake-unavailable` | 唤醒引擎未能加载。核对设备架构、静态 JNI 库和模型资产。 |

默认走 `AudioRecord`。仅在确认固件提供兼容的 `Uni4micHalJNI` 且允许普通应用访问时，加 `-TryArray` 尝试四麦。适配参考 3448 版固件接口，厂商算法在独立的应用子进程运行，PCM 通过私有管道交给唤醒服务。初始化失败、读取超时、子进程退出或持续 12 秒全零时，回退到 Android 录音。网关显示实际路径，不能据此推断拾音距离或降噪效果。

## 1. 启动检测模式

准备一台内网电脑或 NAS 作为网关。按[主项目说明](../README.md#快速开始)安装 Python 依赖。在仓库根目录运行，替换为**网关**的固定私有 IPv4，不是音箱的 IP。

```powershell
python -m r1.setup --bind <网关的私有IPv4>
python -m r1.gateway
```

初次生成证书和独立配对密钥，重复初始化会拒绝覆盖。设备仅连接 `wss://<网关>:8445/r1`，请限制为可信内网和指定设备访问。检测模式不需要转写模型，不接收语音；设备只上报拾音状态和唤醒事件。

## 2. 构建并配对

客户端面向 Android 5.1 / ARMv7。构建机需要 PowerShell 7.3+、JDK 17、Android SDK Platform 36、Build Tools 36.1.0、Platform Tools、curl 和 tar。设置 `JAVA_HOME` 和 `ANDROID_HOME`。如果网关在另一台机器，先将 `r1/private/gateway.pem` 和 `host.txt` 安全复制到构建机同名目录，**不要复制服务端私钥**。

```powershell
# 标准麦克风
.\r1\build.ps1

# 或：尝试兼容的系统四麦库，唤醒参数使用当前默认值
.\r1\build.ps1 -TryArray -Threshold 0.18 -Score 1.6
```

两条构建命令选一条。脚本校验下载依赖的 SHA-256，使用静态链接 ONNX Runtime 的 Sherpa AAR，签名后验证 `r1/build/VoiceAgent-Web-R1.apk`。重新构建时先把旧 `build/` 整体移出仓库，保留原签名材料。APK 内含地址及公钥证书，不含配对密钥；不要公开自用包。

只对本人拥有且已经授权调试的设备操作。确认系统时间正确、安装包来源可信、没有其他应用同时占用麦克风。网关和构建机不同时，配对前临时安全复制 `r1/private/pair` 至构建机同名位置。使用可信的有线或隔离调试连接，核对序列号：

```powershell
adb devices
.\r1\install.ps1 -Serial '<已确认的设备序列号>'
```

已通过系统安装器安装**同一份 APK** 时，可加 `-PairOnly` 跳过安装。脚本核对本地签名和设备 APK 字节，再通过一次性公钥挑战传递密钥。配对结束移除多余的密钥副本，关闭调试。日常运行不依赖 ADB，不需要网络调试服务。

在网关看到 `Mic:` 后，说「你好小智」。检测模式会响一声短提示音，网关记录一次 `Wake`。客户端名为 `org.voiceagent.web.r1`；不用时请在系统设置中停用或卸载此应用。

## 3. 调唤醒灵敏度

先固定音箱摆放位置和播放音量，把同一句话在近处、远处、侧面各说几遍，再播放一段没有唤醒词的日常对白。每次只改一项。

- 默认置信阈值 **0.18**、关键词分数 **1.6**、尾部空白数 **1**。误唤醒多先试 `-Threshold 0.22` 或 `0.25`；远处漏唤醒多可试 `0.15`。参数随 APK 构建，改后需重新安装。
- 轻声增益只用于唤醒检测。每帧 40 ms，安静语音最多放大 2.6 倍，遇到大声快速收回。网关只对四麦路径的低电平语音另做峰值保护和增益补偿，在转写前处理。
- 不用反复装包也能先比较阈值。准备本人同意使用的单声道 16 kHz PCM16 WAV，每段不超过 30 秒。正样本各含一次唤醒词，负样本不含。运行：

```powershell
python -m r1.check_wake --positive near.wav far.wav --negative conversation.wav music.wav --thresholds 0.15 0.18 0.22 0.25
```

脚本读取本地构建的模型，列出命中数和误触发数，不上传文件。离线样本不含实时回放参考，最终请在音箱上复测。

## 4. 按需开启语音对话

从主项目准备 Silero VAD、SenseVoice Small 后，停止检测模式，任选一种方式重新启动：

```powershell
# 本机识别，本机 AnifLive 合成；服务不可用时不会转到在线合成
python -m r1.gateway --talk local

# 或明确同意把回复文字发给微软 Edge TTS
python -m r1.gateway --talk edge
```

未配置模型接口时，音箱复述识别结果。需要问答时，在启动网关的终端设置 `R1_CHAT_URL`（兼容 Chat Completions 的完整 HTTPS 地址，或回环 IP 的本地 HTTP 地址）和 `R1_CHAT_MODEL`，可选 `R1_CHAT_KEY` 通过安全的进程环境注入。只向该接口发送当次识别文字，不执行模型返回的工具调用。

对话模式下直接说「你好小智，现在几点了」。每次本地唤醒后最多发送 16 秒音频，检测到一句话结束即停止上送。播报中可再次唤醒打断。普通对话模式下网关不保存录音、转写或对话历史；外部服务的处理方式以所选服务为准。

## 安全与验证

- `r1/private/` 存放证书、密钥和签名材料，限制为运行账户可读。请勿分享目录、日志或自用 APK。更换地址或证书、配对密钥泄露时，停网关，使用新目录重新初始化，仅保留本机签名密钥和密码。重建 APK，在目标设备清除**本应用**数据并重新配对。自签证书有效期一年。
- 在仓库根目录运行 `python -m unittest -v test_r1_gateway`。纯 Java 算法测试：

```powershell
$classes = Join-Path $env:TEMP ("r1-test-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $classes | Out-Null
javac -encoding UTF-8 -d $classes r1/android/FrontEnd.java r1/android/RefEcho.java r1/tests/FrontEndTest.java
java -cp $classes org.voiceagent.web.r1.FrontEndTest
```

- 这些测试覆盖增益、通道提取、静音检测、参考回声、WSS 鉴权、上传窗口和打断。公开客户端尚未在目标固件上复测四麦权限、回声及远场唤醒率。
- 构建会下载 [sherpa-onnx 及 WenetSpeech 唤醒模型](https://github.com/k2-fsa/sherpa-onnx/releases)、[OkHttp](https://github.com/square/okhttp)、[Okio](https://github.com/square/okio) 和 [Kotlin](https://github.com/JetBrains/kotlin) 依赖。各自遵循上游授权。仓库只含代码及接口声明，不分发系统四麦库、固件、模型或签名包。
