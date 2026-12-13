/**
 * dsh-voice-bridge: In-process DeepSeek Harness bridge plugin for VoiceAgent-Web.
 *
 * Runs directly inside the `dsh web` Host process so VoiceAgent-Web shares:
 *   - Genuine `dsh-agent-loop` (NO custom agent loop)
 *   - `voice-foreground` (low effort, spoken voice) & `voice-shadow` (max effort, maxDepth=2) presets
 *   - `dsh-mnemon` layered memory, `dsh-music-panel` (`music_control`), all DSH skills & MCP/tools
 *   - Real-time SSE token streaming, instant barge-in cancellation (`agent.cancel({ kind: 'user' })`),
 *     live subagent tree observability (depth 1 + depth 2), and explicit deliverables tracking.
 *
 * Security: Every `/voice-bridge/*` route is strictly restricted to loopback clients (127.0.0.1 / ::1).
 *
 * @module dsh-voice-bridge
 */

import { randomUUID } from 'node:crypto'
import { installMemory, speakerAuth, speakerPrompt, speakerTools, speakerWorkspace, verifyProfile } from './memory.js'

import { createPlanner, timeHint } from './voice-planner.js'
import { installRing, installShadowRing } from './ring.js'
import { installVoiceShadow } from './voice-shadow.js'
import { notify } from './r1-notify.js'

export const name = 'voice-bridge'
export const inject = ['agents', 'sessions', 'webServer', 'subagents', 'tools']

const PREFIX = '/voice-bridge'
const MAX_BODY_BYTES = 16 * 1024 * 1024 // Allow base64 screenshots up to 16MB

const WMO_ZH = {
  0: '晴', 1: '大部晴朗', 2: '多云', 3: '阴',
  45: '雾', 48: '冻雾',
  51: '小毛毛雨', 53: '毛毛雨', 55: '浓毛毛雨',
  61: '小雨', 63: '中雨', 65: '大雨',
  66: '冻雨', 67: '大冻雨',
  71: '小雪', 73: '中雪', 75: '大雪', 77: '雪粒',
  80: '小阵雨', 81: '中阵雨', 82: '强阵雨',
  85: '阵雪', 86: '大阵雪',
  95: '雷阵雨', 96: '雷阵雨伴冰雹', 99: '强雷阵雨伴冰雹',
}

function isLoopback(req) {
  const addr = req.socket?.remoteAddress
  if (!addr) return false
  return addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1' || addr.startsWith('127.')
}

const VOICE_AGENT_BASE = process.env.VOICE_AGENT_BASE || 'http://127.0.0.1:8440'

async function voiceAgentJson(path, init = {}) {
  const resp = await fetch(VOICE_AGENT_BASE + path, {
    ...init,
    headers: { 'content-type': 'application/json', ...(init.headers || {}) },
    signal: AbortSignal.timeout(25000),
  })
  const text = await resp.text()
  let data = {}
  try {
    data = JSON.parse(text)
  } catch {
    data = { ok: false, error: text.slice(0, 300) || `HTTP ${resp.status}` }
  }
  if (!resp.ok && !data.error) data.error = `VoiceAgent-Web HTTP ${resp.status}`
  return data
}

function sendJson(res, status, payload) {
  if (res.writableEnded || res.destroyed) return
  const body = JSON.stringify(payload)
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(body),
  })
  res.end(body)
}

function readJson(req, cap = MAX_BODY_BYTES) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let size = 0
    req.on('data', (chunk) => {
      size += chunk.length
      if (size > cap) {
        reject(new Error('request body too large'))
        req.destroy()
        return
      }
      chunks.push(chunk)
    })
    req.on('end', () => {
      if (chunks.length === 0) {
        resolve({})
        return
      }
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')))
      } catch {
        reject(new Error('invalid json body'))
      }
    })
    req.on('error', reject)
  })
}

function extractTextFromBlocks(blocks) {
  if (!Array.isArray(blocks)) return ''
  const parts = []
  for (const b of blocks) {
    if (b && typeof b === 'object' && b.type === 'text' && typeof b.text === 'string') {
      parts.push(b.text)
    }
  }
  return parts.join('')
}

function safeJsonParse(raw) {
  if (typeof raw !== 'string') return raw && typeof raw === 'object' ? raw : {}
  try {
    return JSON.parse(raw)
  } catch {
    return {}
  }
}

function extractDeliverablesFromArgs(toolName, rawArgs) {
  if (toolName !== 'present') return []
  const args = safeJsonParse(rawArgs)
  const list = []
  if (Array.isArray(args.files)) {
    for (const f of args.files) {
      if (typeof f === 'string' && f.trim()) list.push({ path: f.trim(), label: '' })
      else if (f && typeof f === 'object' && typeof f.path === 'string') {
        list.push({ path: f.path.trim(), label: String(f.title || f.label || f.description || '').trim() })
      }
    }
  } else if (typeof args.path === 'string' && args.path.trim()) {
    list.push({ path: args.path.trim(), label: String(args.title || args.label || args.description || '').trim() })
  }
  return list
}

async function fetchOpenMeteoWeather(location, lat, lon) {
  const url =
    `https://api.open-meteo.com/v1/forecast?latitude=${encodeURIComponent(lat)}&longitude=${encodeURIComponent(lon)}` +
    '&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,uv_index' +
    '&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max' +
    '&timezone=auto&forecast_days=3'
  const resp = await fetch(url, { signal: AbortSignal.timeout(8000) })
  if (!resp.ok) throw new Error(`Open-Meteo HTTP ${resp.status}`)
  const data = await resp.json()
  const cur = data.current || {}
  const daily = data.daily || {}
  const wText = WMO_ZH[cur.weather_code] || `天气码${cur.weather_code}`
  const lines = [
    `${location}当前天气：${wText}，气温 ${cur.temperature_2m ?? '?'}°C（体感 ${cur.apparent_temperature ?? '?'}°C），湿度 ${cur.relative_humidity_2m ?? '?'}%，风速 ${cur.wind_speed_10m ?? '?'} km/h，紫外线 ${cur.uv_index ?? '?'}。`,
  ]
  const dates = daily.time || []
  const dayNames = ['今天', '明天', '后天']
  for (let i = 0; i < Math.min(3, dates.length); i += 1) {
    const dw = WMO_ZH[(daily.weather_code || [])[i]] || '未知'
    const lo = (daily.temperature_2m_min || [])[i]
    const hi = (daily.temperature_2m_max || [])[i]
    const pop = (daily.precipitation_probability_max || [])[i]
    const uv = (daily.uv_index_max || [])[i]
    lines.push(`${dayNames[i]}(${dates[i]})：${dw}，${lo}~${hi}°C，降水概率 ${pop ?? 0}%，最高紫外线 ${uv ?? '?'}。`)
  }
  return lines.join('\n')
}

export function apply(ctx, rawConfig) {
  const cfg = rawConfig && typeof rawConfig === 'object' ? rawConfig : {}
  const defaultCwd = typeof cfg.defaultCwd === 'string' && cfg.defaultCwd ? cfg.defaultCwd : (process.env.VOICE_AGENT_CWD || process.cwd())
  const defaultProvider = typeof cfg.defaultProvider === 'string' && cfg.defaultProvider ? cfg.defaultProvider : (process.env.DSH_DEFAULT_PROVIDER || 'deepseek-official')
  const defaultModel = typeof cfg.defaultModel === 'string' && cfg.defaultModel ? cfg.defaultModel : (process.env.DSH_DEFAULT_MODEL || 'deepseek-flash')
  const defaultEffort = typeof cfg.defaultReasoningEffort === 'string' && cfg.defaultReasoningEffort ? cfg.defaultReasoningEffort : 'low'

  /** @type {Map<string, any>} rootSessionId -> BridgeSession */
  const bridgeSessions = new Map()
  const device = (entry, kind, args) => notify(kind, args, entry)
  const dedicatedSpeaker = /^[a-f0-9]{64}$/.test(process.env.VOICE_R1_BRIDGE_KEY || '')
  const planner = dedicatedSpeaker ? createPlanner(ctx, bridgeSessions, {
    workerPreset: 'voice-speaker',
    provider: defaultProvider, model: defaultModel, send: notify, workspace: () => speakerWorkspace(ctx),
  }) : null
  if (planner) installShadowRing(ctx, bridgeSessions, device)
  else ctx.on('schedule/resolve-agent', (sid, next) => {
    if (String(sid).startsWith('r1-job-')) throw Error('R1 speaker profile is offline')
    return next()
  })
  function installSpeakerTools(agentCtx, sessionId, profile) {
    planner.install(agentCtx, sessionId, profile)
    installVoiceShadow(ctx, agentCtx, sessionId, bridgeSessions, profile, planner, () => speakerWorkspace(ctx))
    installRing(ctx, agentCtx, sessionId, bridgeSessions, profile,
      (kind, args) => device(bridgeSessions.get(sessionId), kind, args))
  }
  /** @type {Map<string, string>} anyDescendantSessionId -> rootSessionId */
  const descendantToRoot = new Map()
  /** @type {Map<string, any>} childSessionId -> tracked subagent state */
  const subagentStates = new Map()
  /** @type {Map<string, string>} childSessionId -> descriptor label captured before subagent/start */
  const pendingDescriptorLabels = new Map()

  function emit(sessionId, eventType, payload) {
    const entry = bridgeSessions.get(sessionId)
    if (!entry) return
    if (entry.profile) {
      if (!['assistant.message', 'turn.end', 'turn.settlement', 'agent.error'].includes(eventType)) return
      if (eventType === 'agent.error' || eventType === 'turn.settlement') payload = {}
      if (entry.review && eventType === 'assistant.message') return
    }
    const frame = `data: ${JSON.stringify({ type: eventType, sessionId, ts: Date.now(), ...payload })}\n\n`
    for (const res of entry.clients) {
      if (res.writableEnded || res.destroyed) {
        entry.clients.delete(res)
        continue
      }
      try {
        res.write(frame)
      } catch {
        entry.clients.delete(res)
      }
    }
  }

  function findRootSessionId(agentOrSessionId) {
    const id = String(agentOrSessionId || '')
    if (!id) return null
    if (bridgeSessions.has(id)) return id
    if (descendantToRoot.has(id)) return descendantToRoot.get(id)
    const live = ctx.agents.get(id)
    let parentId = live?.session?.header?.parentSession
    let hops = 0
    while (parentId && hops < 8) {
      const pStr = String(parentId)
      if (bridgeSessions.has(pStr)) {
        descendantToRoot.set(id, pStr)
        return pStr
      }
      if (descendantToRoot.has(pStr)) {
        const root = descendantToRoot.get(pStr)
        descendantToRoot.set(id, root)
        return root
      }
      parentId = ctx.agents.get(pStr)?.session?.header?.parentSession
      hops += 1
    }
    return null
  }

  // ── Voice-native DSH tools (`voice_get_weather`, `voice_set_timer`) ─────────
  const tools = ctx.tools
  if (tools && typeof tools.register === 'function') {
    ctx.effect(() => {
      const d1 = tools.register(
        {
          name: 'voice_get_weather',
          description:
            '查询全球任意省、市、区、县、乡镇或海外景点的实时及未来3天天气（温度、体感、湿度、风速、降水概率、紫外线）。问外地天气时调用，必须提供准确经纬度。',
          parameters: {
            type: 'object',
            properties: {
              location: { type: 'string', description: '准确地点名称，例如 北京市海淀区、杭州市西湖区、日本东京' },
              latitude: { type: 'number', description: '十进制纬度（北纬为正）' },
              longitude: { type: 'number', description: '十进制经度（东经为正）' },
            },
            required: ['location', 'latitude', 'longitude'],
            additionalProperties: false,
          },
          output: {
            schema: { type: 'object', properties: { report: { type: 'string' } }, additionalProperties: true },
            render: (args, value) => [{ type: 'text', text: String(value?.report || '') }],
          },
          async execute(args) {
            const loc = String(args?.location || '目标地点').trim()
            const lat = Number(args?.latitude)
            const lon = Number(args?.longitude)
            if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
              return { report: `经纬度无效：lat=${args?.latitude}, lon=${args?.longitude}` }
            }
            const report = await fetchOpenMeteoWeather(loc, lat, lon)
            return { report }
          },
        },
        {},
      )
      const d2 = tools.register(
        {
          name: 'voice_set_timer',
          description: '为用户设置一个语音倒计时提醒或闹钟，到点后语音客户端自动响铃并口播提醒。',
          parameters: {
            type: 'object',
            properties: {
              seconds: { type: 'integer', description: '倒计时总秒数（5 到 86400 之间）' },
              label: { type: 'string', description: '简短提醒事项，例如 喝水、关火、开会' },
            },
            required: ['seconds', 'label'],
            additionalProperties: false,
          },
          output: {
            schema: { type: 'object', properties: { ok: { type: 'boolean' }, message: { type: 'string' } }, additionalProperties: true },
            render: (args, value) => [{ type: 'text', text: String(value?.message || '') }],
          },
          async execute(args) {
            const seconds = Math.max(5, Math.min(86400, Math.round(Number(args?.seconds) || 60)))
            const label = String(args?.label || '提醒').trim().slice(0, 32) || '提醒'
            const initiator = ctx.agents.currentInitiator()
            const rootId = initiator ? findRootSessionId(initiator.id) : null
            if (rootId) {
              emit(rootId, 'timer.created', { seconds, label })
            } else {
              for (const sid of bridgeSessions.keys()) emit(sid, 'timer.created', { seconds, label })
            }
            return { ok: true, seconds, label, message: `已创建 ${seconds} 秒后的语音提醒：${label}` }
          },
        },
        {},
      )
      const d3 = tools.register(
        {
          name: 'xiaozhi_list_devices',
          description:
            '列出当前在线的小智设备（ESP32 桌面机器人或网页模拟器）以及每台设备通过 MCP 暴露的工具目录。用户想控制设备（音量、屏幕亮度、重启等）或问“设备能做什么”时先调用它。',
          parameters: { type: 'object', properties: {}, additionalProperties: false },
          output: {
            schema: { type: 'object', properties: { report: { type: 'string' } }, additionalProperties: true },
            render: (args, value) => [{ type: 'text', text: String(value?.report || '') }],
          },
          async execute() {
            const data = await voiceAgentJson('/api/xiaozhi/mcp/devices')
            if (data.error) return { report: `查询失败：${data.error}` }
            const devices = Array.isArray(data.devices) ? data.devices : []
            if (!devices.length) return { report: '现在没有在线的小智设备（设备未连接，或模拟器未打开）。' }
            const lines = [`在线设备 ${devices.length} 台：`]
            for (const d of devices) {
              const kind = d.simulator ? '网页模拟器' : '真机'
              const mcp = d.mcp_ready ? d.mcp_version || '已就绪' : '未就绪'
              lines.push(`- ${d.device_id}（${kind}，MCP ${mcp}）`)
              const list = Array.isArray(d.tools) ? d.tools : []
              if (!list.length) {
                lines.push('  暂无可用工具')
                continue
              }
              for (const t of list) {
                const schema = t.input_schema ? JSON.stringify(t.input_schema) : '{}'
                lines.push(`  · ${t.name} — ${t.description || '（无说明）'}；参数：${schema.slice(0, 300)}`)
              }
            }
            return { report: lines.join('\n') }
          },
        },
        {},
      )
      const d4 = tools.register(
        {
          name: 'xiaozhi_device_call',
          description:
            '调用小智设备上的一个 MCP 工具来控制设备。常见标准工具可直接调用（单台设备时 device_id 留空）：self.audio_speaker.set_volume({"volume": 0..100})、self.screen.set_brightness({"brightness": 0..100})、self.get_device_status({})、self.screen.set_theme({"theme": "light"|"dark"})、self.reboot({})。其他工具请先通过 xiaozhi_list_devices 确认名称与参数，不要编造工具。',
          parameters: {
            type: 'object',
            properties: {
              tool: { type: 'string', description: '设备工具名，例如 self.audio_speaker.set_volume' },
              arguments: {
                type: 'object',
                description: '工具参数对象，字段必须符合该工具的 inputSchema',
                additionalProperties: true,
              },
              device_id: { type: 'string', description: '目标设备 ID；只有一台设备在线时留空即可' },
            },
            required: ['tool'],
            additionalProperties: false,
          },
          output: {
            schema: { type: 'object', properties: { report: { type: 'string' } }, additionalProperties: true },
            render: (args, value) => [{ type: 'text', text: String(value?.report || '') }],
          },
          async execute(args) {
            const tool = String(args?.tool || '').trim()
            if (!tool) return { report: '调用失败：缺少工具名 tool' }
            const data = await voiceAgentJson('/api/xiaozhi/mcp/call', {
              method: 'POST',
              body: JSON.stringify({
                name: tool,
                tool,
                arguments: args?.arguments && typeof args.arguments === 'object' ? args.arguments : {},
                device_id: String(args?.device_id || ''),
              }),
            })
            if (!data.ok) {
              const extra =
                Array.isArray(data.devices) && data.devices.length ? `（在线设备：${data.devices.join('、')}）` : ''
              return { report: `调用 ${tool} 失败：${data.error || '未知错误'}${extra}` }
            }
            const out = String(data.text || '').trim()
            return {
              report: `已在设备 ${data.device_id} 上执行 ${tool}，返回：${out || '（无返回内容）'}${
                data.is_error ? '（设备报告执行出错）' : ''
              }`,
            }
          },
        },
        {},
      )
      return () => {
        if (typeof d1 === 'function') d1()
        if (typeof d2 === 'function') d2()
        if (typeof d3 === 'function') d3()
        if (typeof d4 === 'function') d4()
      }
    }, 'voice-bridge-tools')
  }

  // ── Observe live DSH agent & subagent lifecycle events ──────────────────────
  ctx.effect(() => {
    const offStatus = ctx.on('agent/status', ({ agent, status }) => {
      const id = String(agent.id)
      if (bridgeSessions.has(id)) {
        emit(id, 'agent.status', { status })
        return
      }
      const rootId = findRootSessionId(id)
      if (rootId) {
        const st = subagentStates.get(id)
        if (st) {
          st.status = status
          emit(rootId, 'subagent.status', {
            id,
            parentSessionId: st.parentSessionId,
            depth: st.depth,
            status,
          })
        }
      }
    })

    const offError = ctx.on('agent/error', ({ agent, turn, step, error }) => {
      const id = String(agent.id)
      const msg = error instanceof Error ? error.message : String(error ?? 'Unknown error')
      if (bridgeSessions.has(id)) {
        emit(id, 'agent.error', { turn, step, message: msg })
        return
      }
      const rootId = findRootSessionId(id)
      if (rootId) {
        emit(rootId, 'subagent.error', { id, turn, step, message: msg })
      }
    })

    const offStream = ctx.on('agent/assistant-stream', ({ agent, frame }) => {
      const id = String(agent.id)
      if (bridgeSessions.has(id)) {
        const entry = bridgeSessions.get(id)
        if (frame.type === 'start') {
          entry.activeTurn = frame.turn
          entry.activeStep = frame.step
          emit(id, 'assistant.step_start', { turn: frame.turn, step: frame.step })
        } else if (frame.type === 'chunk') {
          const ch = frame.chunk
          if (ch.type === 'text-delta' && ch.text) {
            emit(id, 'assistant.delta', { turn: entry.activeTurn, step: entry.activeStep, delta: ch.text })
          } else if (ch.type === 'reasoning-delta' && ch.text) {
            emit(id, 'assistant.reasoning', { turn: entry.activeTurn, step: entry.activeStep, delta: ch.text })
          }
        }
        return
      }

      // Live progress streaming from Shadow (depth 1) or Grandchild (depth 2) subagents
      const rootId = findRootSessionId(id)
      if (!rootId) return
      const st = subagentStates.get(id)
      if (!st) return
      const now = Date.now()
      if (frame.type === 'chunk') {
        const ch = frame.chunk
        if (ch.type === 'reasoning-delta' && ch.text) {
          st.stage = 'thinking'
          st.reasoningBuf = (st.reasoningBuf + ch.text).slice(-180)
          if (now - st.lastEmitMs >= 500) {
            st.lastEmitMs = now
            emit(rootId, 'subagent.progress', {
              id,
              parentSessionId: st.parentSessionId,
              depth: st.depth,
              stage: 'thinking',
              preview: st.reasoningBuf.trim(),
            })
          }
        } else if (ch.type === 'text-delta' && ch.text) {
          st.stage = 'drafting'
          st.textBuf = (st.textBuf + ch.text).slice(-240)
          if (now - st.lastEmitMs >= 500) {
            st.lastEmitMs = now
            emit(rootId, 'subagent.progress', {
              id,
              parentSessionId: st.parentSessionId,
              depth: st.depth,
              stage: 'drafting',
              preview: st.textBuf.trim(),
            })
          }
        }
      }
    })

    const offSession = ctx.on('session/event', (session, event) => {
      const id = String(session.id)
      // Capture subagent/descriptor label even before subagent/start registers the child
      if (event.type === 'subagent/descriptor') {
        const descLabel = String(event.data?.label || event.data?.description || '').trim()
        if (descLabel) {
          pendingDescriptorLabels.set(id, descLabel)
          if (pendingDescriptorLabels.size > 128) {
            const firstKey = pendingDescriptorLabels.keys().next().value
            if (firstKey !== undefined) pendingDescriptorLabels.delete(firstKey)
          }
          const stExisting = subagentStates.get(id)
          if (stExisting && descLabel !== stExisting.label) {
            stExisting.label = descLabel
            emit(stExisting.rootId, 'subagent.progress', {
              id,
              parentSessionId: stExisting.parentSessionId,
              depth: stExisting.depth,
              stage: stExisting.stage || 'thinking',
              label: stExisting.label,
              preview: '',
            })
          }
        }
      }
      const isRoot = bridgeSessions.has(id)
      const rootId = isRoot ? id : findRootSessionId(id)
      if (!rootId) return

      if (isRoot) {
        const entry = bridgeSessions.get(id)
        if (event.type === 'turn/start') {
          entry.turnCount = event.data?.turn ?? (entry.turnCount + 1)
          entry.currentTurnSettlement = false
          emit(id, 'turn.start', { turn: entry.turnCount })
        } else if (event.type === 'user/message') {
          const msg = event.data?.message || event.data
          const sourceKind = msg?.source?.kind || 'user'
          const isSettlement = sourceKind === 'subagent-settled' || sourceKind === 'agent-message'
          if (isSettlement) {
            entry.currentTurnSettlement = true
            emit(id, 'turn.settlement', {
              turn: event.data?.turn ?? entry.turnCount,
              sourceKind,
              senderSessionId: msg?.source?.senderSessionId ? String(msg.source.senderSessionId) : '',
              summary: String(msg?.source?.summary || ''),
            })
          }
        } else if (event.type === 'tool/call') {
          const callName = String(event.data?.name || '')
          const rawArgs = String(event.data?.arguments || '{}')
          const callId = String(event.data?.callId || '')
          entry.callNameById.set(callId, callName)
          emit(id, 'tool.call', {
            turn: event.data?.turn,
            step: event.data?.step,
            callId,
            name: callName,
            arguments: rawArgs,
          })
          if (callName === 'music_control') {
            entry.pendingMusicCalls.set(callId, safeJsonParse(rawArgs))
          }
        } else if (event.type === 'tool/result') {
          const msg = event.data?.message || {}
          const callId = String(msg.toolCallId || '')
          const callName = entry.callNameById.get(callId) || String(msg.toolName || '')
          const textOut = extractTextFromBlocks(msg.content)
          const isError = Boolean(msg.isError)
          emit(id, 'tool.result', {
            turn: event.data?.turn,
            step: event.data?.step,
            callId,
            name: callName,
            isError,
            output: textOut.slice(0, 1200),
          })
          if (callName === 'music_control') {
            const parsed = entry.pendingMusicCalls.get(callId)
            entry.pendingMusicCalls.delete(callId)
            if (!isError && parsed) {
              emit(id, 'music.command', {
                callId,
                action: String(parsed.action || ''),
                query: String(parsed.query || ''),
                source: String(parsed.source || ''),
              })
            }
          }
        } else if (event.type === 'deliverables/presented') {
          const files = Array.isArray(event.data?.files) ? event.data.files : []
          const delivs = files
            .map((f) => ({
              path: String(f?.path || f?.displayPath || ''),
              title: String(f?.title || f?.name || f?.description || f?.path || '交付文件'),
            }))
            .filter((d) => d.path)
          if (delivs.length > 0) {
            emit(id, 'deliverable.created', { agentId: id, deliverables: delivs })
          }
        } else if (event.type === 'assistant/message') {
          const text = extractTextFromBlocks(event.data?.message?.content)
          if (entry.profile && text.trim() && !event.data?.interrupted)
            entry.spokenTurn = entry.turnCount
          const receipt = entry.clockReceipt?.turn === entry.turnCount ? entry.clockReceipt.receipt : ''
          emit(id, 'assistant.message', {
            turn: event.data?.turn,
            step: event.data?.step,
            text: receipt && !text.includes(receipt) ? receipt : text,
            interrupted: Boolean(event.data?.interrupted),
          })
        } else if (event.type === 'turn/end') {
          if (entry.profile && !entry.currentTurnSettlement && event.data?.reason?.kind === 'completed' && entry.clients.size &&
              entry.spokenTurn === entry.turnCount)
            planner.delivered(entry)
          emit(id, 'turn.end', {
            turn: event.data?.turn ?? entry.turnCount,
            reason: event.data?.reason?.kind || 'completed',
            isSubagentSettlement: Boolean(entry.currentTurnSettlement),
            ...(entry.profile ? { memoryChanged: entry.writes > 0 } : {}),
          })
          entry.currentTurnSettlement = false
        }
      } else {
        // Descendant (Shadow / Grandchild) tool calls, descriptor labels & deliverables
        const st = subagentStates.get(id)
        if (!st) return
        if (event.type === 'subagent/descriptor') {
          const descLabel = String(event.data?.label || event.data?.description || '').trim()
          if (descLabel && descLabel !== st.label) {
            st.label = descLabel
            emit(rootId, 'subagent.progress', {
              id,
              parentSessionId: st.parentSessionId,
              depth: st.depth,
              stage: st.stage || 'thinking',
              label: st.label,
              preview: '',
            })
          }
        } else if (event.type === 'tool/call') {
          const callName = String(event.data?.name || '')
          const callId = String(event.data?.callId || '')
          const rawArgs = String(event.data?.arguments || '{}')
          st.stage = 'tool'
          st.lastTool = callName
          if (callId) st.callNameById.set(callId, callName)
          emit(rootId, 'subagent.tool', {
            id,
            parentSessionId: st.parentSessionId,
            depth: st.depth,
            phase: 'call',
            callId,
            name: callName,
            arguments: rawArgs.slice(0, 300),
          })
          if (callName === 'music_control' && callId) {
            st.pendingMusicCalls.set(callId, safeJsonParse(rawArgs))
          }
        } else if (event.type === 'tool/result') {
          const msg = event.data?.message || {}
          const callId = String(msg.toolCallId || '')
          const callName = st.callNameById.get(callId) || String(msg.toolName || st.lastTool || '')
          const isError = Boolean(msg.isError)
          emit(rootId, 'subagent.tool', {
            id,
            parentSessionId: st.parentSessionId,
            depth: st.depth,
            phase: 'result',
            callId,
            name: callName,
            isError,
            output: extractTextFromBlocks(msg.content).slice(0, 400),
          })
          if (callName === 'music_control' && callId) {
            const parsed = st.pendingMusicCalls.get(callId)
            st.pendingMusicCalls.delete(callId)
            if (!isError && parsed) {
              emit(rootId, 'music.command', {
                callId,
                action: String(parsed.action || ''),
                query: String(parsed.query || ''),
                source: String(parsed.source || ''),
              })
            }
          }
        } else if (event.type === 'deliverables/presented') {
          const files = Array.isArray(event.data?.files) ? event.data.files : []
          const delivs = files
            .map((f) => ({
              path: String(f?.path || f?.displayPath || ''),
              title: String(f?.title || f?.name || f?.description || f?.path || '交付文件'),
            }))
            .filter((d) => d.path)
          if (delivs.length > 0) {
            st.deliverables.push(...delivs)
            emit(rootId, 'deliverable.created', { agentId: id, deliverables: delivs })
          }
        } else if (event.type === 'assistant/message') {
          const text = extractTextFromBlocks(event.data?.message?.content)
          if (text) st.lastAssistantText = text
          if (!event.data?.interrupted && st.voiceOwner && text)
            planner.child(st.voiceOwner, id, st.depth, st.label, 'assistant', text)
        }
      }
    })

    const offSubStart = ctx.on('subagent/start', (info) => {
      const childId = String(info.id)
      const parentId = String(info.parentSessionId || '')
      const rootId = findRootSessionId(parentId) || findRootSessionId(childId)
      if (!rootId) return
      descendantToRoot.set(childId, rootId)
      const liveChild = ctx.agents.get(childId)
      const depth = Number(liveChild?.session?.header?.delegationDepth ?? (parentId === rootId ? 1 : 2))
      const modelSel = liveChild?.model?.current?.() || liveChild?.options || {}
      const prev = subagentStates.get(childId)
      const cachedLabel = pendingDescriptorLabels.get(childId) || ''
      if (cachedLabel) pendingDescriptorLabels.delete(childId)
      let sessionDescLabel = ''
      if (!cachedLabel && liveChild?.session?.events) {
        try {
          for (const ev of liveChild.session.events) {
            if (ev?.type === 'subagent/descriptor' && (ev.data?.label || ev.data?.description)) {
              sessionDescLabel = String(ev.data.label || ev.data.description).trim()
            }
          }
        } catch {}
      }
      const resolvedLabel = String(
        info.label ||
        cachedLabel ||
        sessionDescLabel ||
        prev?.label ||
        liveChild?.session?.header?.title ||
        '后台影子任务',
      )
      const state = {
        id: childId,
        parentSessionId: parentId || prev?.parentSessionId || rootId,
        rootId,
        depth,
        provider: String(info.provider || prev?.provider || 'spawn'),
        label: resolvedLabel,
        model: String(modelSel.model || prev?.model || defaultModel),
        modelProvider: String(modelSel.provider || prev?.modelProvider || defaultProvider),
        reasoningEffort: String(modelSel.reasoningEffort || prev?.reasoningEffort || 'max'),
        status: 'running',
        stage: 'thinking',
        startedAt: Date.now(),
        lastEmitMs: 0,
        reasoningBuf: '',
        textBuf: '',
        lastAssistantText: prev?.lastAssistantText || '',
        lastTool: '',
        callNameById: prev?.callNameById || new Map(),
        pendingMusicCalls: prev?.pendingMusicCalls || new Map(),
        deliverables: prev?.deliverables ? [...prev.deliverables] : [],
        closingMessage: prev?.closingMessage || '',
      }
      // The runtime, never a model argument, supplies the parent and depth.
      const owner = bridgeSessions.get(rootId)
      if (owner?.r1 && owner.profile && !owner.review && !owner.currentTurnSettlement &&
          owner.clients.size && owner.turnCount > 0 &&
          liveChild?.session?.header?.parentSession === parentId &&
          (parentId === rootId || subagentStates.get(parentId)?.voiceOwner?.profile === owner.profile)) {
        state.voiceOwner = { profile: owner.profile }
        planner.child(state.voiceOwner, childId, depth, resolvedLabel, 'user', resolvedLabel)
        if (parentId === rootId && /灯|亮度/.test(owner.voiceRequest || '') &&
            /灯|亮度/.test(resolvedLabel)) owner.ringDelegates.set(childId, owner.turnCount)
      }
      subagentStates.set(childId, state)
      emit(rootId, 'subagent.start', {
        id: state.id,
        parentSessionId: state.parentSessionId,
        depth: state.depth,
        provider: state.provider,
        label: state.label,
        modelProvider: state.modelProvider,
        model: state.model,
        reasoningEffort: state.reasoningEffort,
        startedAt: state.startedAt,
        resumed: Boolean(prev),
      })
    })

    const offSubEnd = ctx.on('subagent/end', (info) => {
      const childId = String(info.id)
      const parentId = String(info.parentSessionId || '')
      const rootId = findRootSessionId(childId) || findRootSessionId(parentId)
      if (!rootId) return
      const st = subagentStates.get(childId)
      bridgeSessions.get(rootId)?.ringDelegates?.delete(childId)
      const lastMsg = info.lastAssistantMessage
      const fromLastMsg = typeof lastMsg === 'string'
        ? lastMsg
        : extractTextFromBlocks(lastMsg?.content || lastMsg)
      const closing = fromLastMsg || extractTextFromBlocks(info.result?.output) || st?.lastAssistantText || st?.textBuf || ''
      const elapsedMs = st ? Math.max(0, Date.now() - st.startedAt) : 0
      if (st?.voiceOwner && fromLastMsg && fromLastMsg !== st.lastAssistantText)
        planner.child(st.voiceOwner, childId, st.depth, st.label, 'assistant', fromLastMsg)
      const stopReason = String(info.stopReason || info.result?.stopReason || 'completed')
      if (st) {
        st.status = 'idle'
        st.stage = stopReason === 'completed' ? 'done' : stopReason
        st.closingMessage = closing
        st.elapsedMs = elapsedMs
      }
      emit(rootId, 'subagent.end', {
        id: childId,
        parentSessionId: parentId,
        depth: st?.depth ?? (parentId === rootId ? 1 : 2),
        label: st?.label || '',
        stopReason,
        closingMessage: closing,
        deliverables: st?.deliverables || [],
        elapsedMs,
      })
    })

    return () => {
      offStatus()
      offError()
      offStream()
      offSession()
      offSubStart()
      offSubEnd()
    }
  }, 'voice-bridge-listeners')

  // Cleanup owned agents on plugin unload
  ctx.effect(() => () => {
    for (const entry of bridgeSessions.values()) {
      for (const res of entry.clients) {
        try { res.end() } catch {}
      }
      void entry.handle.dispose().catch(() => {})
    }
    bridgeSessions.clear()
    descendantToRoot.clear()
    subagentStates.clear()
  }, 'voice-bridge-cleanup')

  async function createVoiceSession(body, profile = null) {
    const review = !!profile?.review
    if (profile) {
      body = { sessionId: body.sessionId, preset: 'voice-speaker', cwd: speakerWorkspace(ctx),
        reasoningEffort: review ? 'max' : defaultEffort }
    }
    const sessionId = typeof body.sessionId === 'string' && body.sessionId.trim() ? body.sessionId.trim() : `voice-${randomUUID()}`
    const cwd = typeof body.cwd === 'string' && body.cwd.trim() ? body.cwd.trim() : defaultCwd
    const provider = typeof body.provider === 'string' && body.provider.trim() ? body.provider.trim() : defaultProvider
    const model = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : defaultModel
    const reasoningEffort = typeof body.reasoningEffort === 'string' && body.reasoningEffort.trim() ? body.reasoningEffort.trim() : defaultEffort
    const requestedPreset = typeof body.preset === 'string' && body.preset.trim() ? body.preset.trim() : 'voice-foreground'

    if (!profile && requestedPreset === 'voice-speaker') throw Error('Reserved preset')
    if (profile && bridgeSessions.has(sessionId)) throw Error('Duplicate session')
    if (bridgeSessions.has(sessionId)) {
      const old = bridgeSessions.get(sessionId)
      bridgeSessions.delete(sessionId)
      for (const res of old.clients) {
        try { res.end() } catch {}
      }
      await old.handle.dispose().catch(() => {})
    }

    const presets = typeof ctx.get === 'function' ? ctx.get('agentPresets') : undefined
    let resolvedPreset = undefined
    let setup = undefined
    if (profile && !presets) throw Error('Speaker preset unavailable')
    if (presets) {
      const resolved = await presets.resolve(requestedPreset)
      resolvedPreset = resolved.id
      if (profile && resolvedPreset !== 'voice-speaker') throw Error('Speaker preset unavailable')
      setup = async (agentCtx) => {
        await presets.mount(agentCtx, resolvedPreset)
        if (profile) {
          // restrict masks global tools; scoped additions are also checked after setup.
          agentCtx.tools.restrict({ allow: review ? [] :
            ctx.tools.schemas().map(t => t.name).filter(n => n === 'voice_get_weather') })
          installMemory(ctx, agentCtx, sessionId, bridgeSessions, profile)
          if (!review) installSpeakerTools(agentCtx, sessionId, profile)
        }
      }
    }

    const agentOptions = {
      provider,
      model,
      reasoningEffort,
    }
    const handle = await ctx.agents.create({
      sessionId,
      agentOptions,
      meta: {
        cwd,
        ...(resolvedPreset ? { agentPreset: resolvedPreset } : {}),
      },
      ...(setup ? { setup } : {}),
    })

    const entry = {
      sessionId,
      profile, r1: !!profile && !review, review, writes: 0,
      handle,
      agent: handle.agent,
      preset: resolvedPreset || 'default',
      cwd,
      clients: new Set(),
      activeTurn: 0,
      activeStep: 0,
      turnCount: 0,
      currentTurnSettlement: false,
      ringDelegates: new Map(),
      callNameById: new Map(),
      pendingMusicCalls: new Map(),
      createdAt: Date.now(),
    }
    bridgeSessions.set(sessionId, entry)

    const sessionTools = ctx.tools && typeof ctx.tools.schemas === 'function'
      ? ctx.tools.schemas(handle.agent).map((t) => t.name)
      : []
    if (profile) {
      if (!sessionTools.includes('voice_memory') ||
          sessionTools.some(name => review ? name !== 'voice_memory' : !speakerTools.has(name))) {
        bridgeSessions.delete(sessionId)
        await handle.dispose()
        throw Error('Unexpected speaker tools')
      }
      return { ok: true, sessionId, tools: sessionTools }
    }
    const skillSvc = ctx.get('skills') || ctx.get('skill')
    let sessionSkills = []
    if (skillSvc && typeof skillSvc.list === 'function') {
      try {
        const rawSkills = await skillSvc.list({ scope: handle.agent, cwd })
        if (Array.isArray(rawSkills)) {
          sessionSkills = rawSkills.map((s) => ({
            name: s.name,
            description: s.description || '',
            source: s.source || 'dsh',
          }))
        }
      } catch {}
    }

    return {
      ok: true,
      sessionId,
      preset: entry.preset,
      provider,
      model,
      reasoningEffort,
      cwd,
      tools: sessionTools,
      skills: sessionSkills,
    }
  }

  async function handleRequest(req, res) {
    if (!isLoopback(req)) {
      return sendJson(res, 403, { ok: false, error: 'loopback only' })
    }
    // An R1 process is a dedicated service: the unrestricted desktop path
    // must not be a second entrance to its sessions or private data directory.
    const dedicated = process.env.VOICE_R1_BRIDGE_KEY !== undefined
    if (dedicated && !speakerAuth(req)) return sendJson(res, 403, { ok: false })
    const parsedUrl = new URL(req.url || '/', 'http://127.0.0.1')
    const rawPath = parsedUrl.pathname
    const subPath = rawPath.startsWith(PREFIX) ? rawPath.slice(PREFIX.length) || '/' : rawPath
    const method = (req.method || 'GET').toUpperCase()

    try {
      // GET /voice-bridge/health
      if (subPath === '/health' && method === 'GET') {
        const llm = ctx.get('llm')
        const presets = ctx.get('agentPresets')
        const skillSvc = ctx.get('skills') || ctx.get('skill')
        const providers = llm && typeof llm.listProviders === 'function' ? llm.listProviders() : []
        const modelsByProvider = {}
        if (llm && typeof llm.listModels === 'function') {
          for (const p of providers) {
            try {
              modelsByProvider[p.id] = await llm.listModels(p.id)
            } catch {
              modelsByProvider[p.id] = []
            }
          }
        }
        let presetIds = []
        if (presets && typeof presets.list === 'function') {
          try {
            presetIds = (await presets.list()).map((p) => p.id)
          } catch {}
        }
        const toolsSvc = ctx.tools
        const toolNames = toolsSvc && typeof toolsSvc.schemas === 'function'
          ? toolsSvc.schemas().map((t) => t.name)
          : []
        let skillList = []
        if (skillSvc && typeof skillSvc.list === 'function') {
          try {
            const sampleAgent = bridgeSessions.size > 0 ? bridgeSessions.values().next().value?.agent : undefined
            const rawSkills = await skillSvc.list(sampleAgent ? { scope: sampleAgent } : {})
            if (Array.isArray(rawSkills)) {
              skillList = rawSkills.map((s) => ({
                name: s.name,
                description: s.description || '',
                source: s.source || 'dsh',
              }))
            }
          } catch {}
        }
        return sendJson(res, 200, {
          ok: true,
          bridge: 'dsh-voice-bridge',
          activeSessions: bridgeSessions.size,
          defaultProvider,
          defaultModel,
          defaultEffort,
          presets: presetIds,
          providers,
          modelsByProvider,
          globalTools: toolNames,
          musicToolAvailable: toolNames.includes('music_control'),
          mnemonActive: Boolean(
            ctx.get('mnemon') ||
            ctx.get('mnemonStarterReady') ||
            toolNames.some((n) => n.toLowerCase().includes('memory') || n.toLowerCase().includes('mnemon')),
          ),
          skills: skillList,
        })
      }

      // POST /voice-bridge/session/create
      if (subPath === '/session/create' && method === 'POST') {
        const body = await readJson(req)
        const reserved = typeof body.sessionId === 'string' && body.sessionId.trim().startsWith('r1-')
        if (dedicated && !reserved) return sendJson(res, 403, { ok: false })
        let profile = null
        if (reserved) {
          profile = verifyProfile(body)
          if (!dedicated || !profile) return sendJson(res, 403, { ok: false })
        }
        const created = await createVoiceSession(body, profile)
        return sendJson(res, 200, created)
      }

      // Match /session/:id/...
      const m = /^\/session\/([^/]+)(\/.*)?$/.exec(subPath)
      if (!m) {
        return sendJson(res, 404, { ok: false, error: `unknown route: ${method} ${subPath}` })
      }
      const sessionId = decodeURIComponent(m[1])
      const action = m[2] || '/'
      const entry = bridgeSessions.get(sessionId)
      if (entry?.profile && (!speakerAuth(req) || !['/events', '/prompt', '/cancel', '/dispose'].includes(action))) {
        return sendJson(res, 403, { ok: false })
      }
      if (!entry) {
        return sendJson(res, 404, { ok: false, error: `session not found: ${sessionId}` })
      }

      // GET /voice-bridge/session/:id/events (SSE)
      if (action === '/events' && method === 'GET') {
        res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-cache, no-transform',
          'connection': 'keep-alive',
          'x-accel-buffering': 'no',
        })
        res.write(`data: ${JSON.stringify({ type: 'bridge.ready', sessionId, status: entry.agent.status, preset: entry.preset })}\n\n`)
        entry.clients.add(res)
        const keepalive = setInterval(() => {
          if (res.writableEnded || res.destroyed) {
            clearInterval(keepalive)
            entry.clients.delete(res)
            return
          }
          try { res.write(': ping\n\n') } catch {}
        }, 15000)
        req.on('close', () => {
          clearInterval(keepalive)
          entry.clients.delete(res)
        })
        return
      }

      // POST /voice-bridge/session/:id/prompt
      if (action === '/prompt' && method === 'POST') {
        const body = await readJson(req)
        let text = String(body.text || '').trim()
        if (entry.profile) {
          if (!text || entry.prompted || body.imageBase64 || !entry.clients.size || entry.cwd !== speakerWorkspace(ctx)) {
            return sendJson(res, 403, { ok: false })
          }
          entry.prompted = true
          if (!entry.review) entry.voiceRequest = text
          text = await speakerPrompt(entry, text)
          if (!entry.review) text = [timeHint, planner.inbox(entry), text].filter(Boolean).join('\n')
        }
        const content = []
        if (text) content.push({ type: 'text', text })

        if (typeof body.imageBase64 === 'string' && body.imageBase64.trim()) {
          const attachments = ctx.get('attachments')
          if (attachments && typeof attachments.saveImages === 'function') {
            let rawB64 = body.imageBase64.trim()
            let mediaType = String(body.imageMime || 'image/jpeg')
            const dataUrlMatch = /^data:([^;]+);base64,(.+)$/s.exec(rawB64)
            if (dataUrlMatch) {
              mediaType = dataUrlMatch[1]
              rawB64 = dataUrlMatch[2]
            }
            const data = Buffer.from(rawB64, 'base64')
            const [ref] = await attachments.saveImages([{ data, mediaType, name: 'pc-screen.jpg' }])
            if (ref) content.push({ type: 'image', attachment: ref })
          }
        }

        if (content.length === 0) {
          return sendJson(res, 400, { ok: false, error: 'empty prompt content' })
        }

        const msgId = randomUUID()
        const userMsg = Object.freeze({
          id: msgId,
          role: 'user',
          content,
          source: { kind: 'user' },
        })
        const mode = body.mode === 'steer' ? 'steer' : 'followup'
        if (mode === 'steer') entry.agent.steer(userMsg)
        else entry.agent.followup(userMsg)

        return sendJson(res, 200, { ok: true, messageId: msgId, mode })
      }

      // POST /voice-bridge/session/:id/cancel
      if (action === '/cancel' && method === 'POST') {
        const body = await readJson(req).catch(() => ({}))
        const keepInbox = Boolean(body.keepInbox)
        entry.agent.cancel({ kind: 'user' }, { keepInbox })
        return sendJson(res, 200, { ok: true, status: entry.agent.status })
      }

      // POST /voice-bridge/session/:id/model
      if (action === '/model' && method === 'POST') {
        const body = await readJson(req)
        const cur = entry.agent.model.current() || entry.agent.options || {}
        const provider = String(body.provider || cur.provider || defaultProvider)
        const model = String(body.model || cur.model || defaultModel)
        const effort = typeof body.reasoningEffort === 'string' && body.reasoningEffort.trim()
          ? body.reasoningEffort.trim()
          : cur.reasoningEffort
        entry.agent.model.select({
          provider,
          model,
          ...(effort ? { reasoningEffort: effort } : {}),
        })
        return sendJson(res, 200, { ok: true, selection: entry.agent.model.current() })
      }

      // GET /voice-bridge/session/:id/subagents
      if (action === '/subagents' && method === 'GET') {
        const rows = []
        for (const st of subagentStates.values()) {
          if (st.rootId === sessionId) {
            rows.push({
              id: st.id,
              parentSessionId: st.parentSessionId,
              depth: st.depth,
              provider: st.provider,
              label: st.label,
              model: st.model,
              reasoningEffort: st.reasoningEffort,
              status: ctx.agents.get(st.id)?.status || st.status,
              stage: st.stage,
              startedAt: st.startedAt,
              elapsedMs: st.status === 'running' ? Date.now() - st.startedAt : (st.elapsedMs || 0),
              closingMessage: st.closingMessage || st.lastAssistantText || '',
              deliverables: st.deliverables || [],
            })
          }
        }
        return sendJson(res, 200, { ok: true, subagents: rows })
      }

      // POST /voice-bridge/session/:id/subagent/interrupt
      if (action === '/subagent/interrupt' && method === 'POST') {
        const body = await readJson(req)
        const childId = String(body.childId || '').trim()
        if (!childId) return sendJson(res, 400, { ok: false, error: 'missing childId' })
        if (findRootSessionId(childId) !== sessionId) {
          return sendJson(res, 403, { ok: false, error: 'child subagent does not belong to this session' })
        }
        ctx.subagents.interrupt(childId, { kind: 'ancestor', agent: entry.agent })
        return sendJson(res, 200, { ok: true, childId })
      }

      // POST /voice-bridge/session/:id/subagent/message
      if (action === '/subagent/message' && method === 'POST') {
        const body = await readJson(req)
        const childId = String(body.childId || '').trim()
        const text = String(body.text || '').trim()
        if (!childId || !text) return sendJson(res, 400, { ok: false, error: 'missing childId or text' })
        if (findRootSessionId(childId) !== sessionId) {
          return sendJson(res, 403, { ok: false, error: 'child subagent does not belong to this session' })
        }
        const ac = new AbortController()
        const receipt = await ctx.subagents.sendMessage(
          entry.agent,
          childId,
          [{ type: 'text', text }],
          { signal: ac.signal },
        )
        return sendJson(res, 200, { ok: true, childId, receipt })
      }

      // POST /voice-bridge/session/:id/dispose
      if (action === '/dispose' && method === 'POST') {
        bridgeSessions.delete(sessionId)
        for (const [descId, rId] of Array.from(descendantToRoot.entries())) {
          if (rId === sessionId) {
            descendantToRoot.delete(descId)
            subagentStates.delete(descId)
          }
        }
        for (const [subId, st] of Array.from(subagentStates.entries())) {
          if (st.rootId === sessionId) {
            subagentStates.delete(subId)
          }
        }
        for (const r of entry.clients) {
          try { r.end() } catch {}
        }
        await entry.handle.dispose().catch(() => {})
        return sendJson(res, 200, { ok: true })
      }

      return sendJson(res, 404, { ok: false, error: `unknown session route: ${method} ${action}` })
    } catch (error) {
      if (subPath.includes('/r1-') || subPath === '/session/create') return sendJson(res, 500, { ok: false })
      ctx.logger?.warn?.(`[voice-bridge] ${method} ${subPath} error: ${error instanceof Error ? error.stack || error.message : String(error)}`)
      return sendJson(res, 500, { ok: false, error: error instanceof Error ? error.message : String(error) })
    }
  }

  ctx.effect(() => {
    const dispose = ctx.webServer.register({
      kind: 'prefix',
      path: PREFIX,
      handler: handleRequest,
    })
    return () => {
      if (typeof dispose === 'function') dispose()
    }
  }, 'voice-bridge-http')
}
