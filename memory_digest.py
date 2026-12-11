"""Post-session memory digest.

When a conversation ends (30 minutes of inactivity, or the user starting a new one) a
max-effort DSH agent (`voice-shadow` preset) reviews the finished transcript, compares it
with the existing memory files of the project and writes down only what is worth keeping.
It runs fully in the background: no WebSocket client is required and nothing is spoken.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from conversation_store import ROOT, Conversation, ConversationStore
from llm_agent import DshBridgeClient, resolve_dsh_route

log = logging.getLogger("voice-agent.memory-digest")

DIGEST_PRESET = "voice-shadow"
DIGEST_EFFORT = "max"
DIGEST_TIMEOUT_S = 20 * 60
# A finished conversation is archived immediately, but the digest agent only starts this
# long after the end, so anything still settling (late shadow reports, a closing turn) is
# already in the transcript.
DIGEST_DELAY_S = 10 * 60
MAX_TRANSCRIPT_CHARS = 24000

MEMORY_FILES_HINT = (
    f"- {ROOT / 'MEMORY.md'}（项目工作记忆：当前状态 / 关键决策与约束 / 踩坑 / 索引）\n"
    f"- {ROOT / 'memory'}\\*.md（专题记忆与参考架构）"
)


def build_transcript(conv: Conversation, limit: int = MAX_TRANSCRIPT_CHARS) -> str:
    lines: list[str] = []
    for m in conv.messages:
        role = m.get("role")
        who = "用户" if role == "user" else "助手" if role == "assistant" else "影子子代理"
        text = re.sub(r"\s+", " ", str(m.get("text") or "")).strip()
        if not text:
            continue
        stamp = time.strftime("%H:%M", time.localtime(float(m.get("ts") or 0)))
        lines.append(f"[{stamp}] {who}：{text}")
    out = "\n".join(lines)
    if len(out) > limit:
        out = "…（更早的内容已截断）…\n" + out[-limit:]
    return out


def build_digest_prompt(conv: Conversation, transcript: str) -> str:
    started = time.strftime("%Y-%m-%d %H:%M", time.localtime(conv.created_ts))
    ended = time.strftime("%Y-%m-%d %H:%M", time.localtime(conv.ended_ts or time.time()))
    return f"""你是一次语音对话结束后的【记忆沉淀代理】。这次对话已经归档，请把其中值得长期记住的内容沉淀到项目记忆里。

第一步：先读取现有记忆文件，了解已经记了什么：
{MEMORY_FILES_HINT}

第二步：对照现有内容，只沉淀稳定、未来对话用得上的信息：
- 用户的长期偏好、习惯、常用设备/地点、长期目标、明确要求记住的事实；
- 项目层面的决策、约束、踩坑结论、已排除的方案；
- 已经在记忆里且内容一致的信息，不要重复写；
- 与现有记忆冲突时，以用户在本次对话里明确表达的为准，直接修正对应条目；过时条目可以删改。

第三步：写入位置与边界（严格遵守）：
- 只能修改 {ROOT / 'MEMORY.md'} 和 {ROOT / 'memory'}\\ 目录下的 .md 文件，其他任何文件都不要动；
- 用户偏好/画像类内容写入 memory/user-profile.md（不存在就创建），并在 MEMORY.md 的「外部线索与索引」里加一行索引；
- 工程/项目类结论更新 MEMORY.md 里对应的小节，保持简洁，不要堆砌流水账；
- 绝不写入密钥、令牌、密码、身份证号、银行卡号等敏感信息，也不要记录一次性的闲聊、天气查询、点歌记录。

第四步：最后用 3～6 句话说明你新增或更新了哪些记忆条目；如果这次对话没有任何值得沉淀的内容，就一个文件都不要改，只回复一行：无需沉淀。

本次对话（会话 {conv.id}，{started} → {ended}，共 {len(conv.messages)} 条消息）：
{transcript}
"""


async def run_memory_digest(
    *,
    dsh: DshBridgeClient,
    settings: dict[str, Any],
    conv: Conversation,
    store: ConversationStore,
) -> None:
    """Review one finished conversation and persist the digest result on the record."""
    transcript = build_transcript(conv)
    if not transcript:
        conv.memory = {"status": "skipped", "ts": time.time(), "text": "本次会话没有可提炼的内容"}
        store.save(conv)
        return

    conv.memory = {"status": "running", "ts": time.time()}
    store.save(conv)

    provider, model, _ = resolve_dsh_route(str(settings.get("llm_profile") or "deepseek-official-flash"), "low")
    session_id: str | None = None
    stop = asyncio.Event()
    pump: asyncio.Task | None = None
    try:
        created = await dsh.create_session(
            provider=provider,
            model=model,
            reasoning_effort=DIGEST_EFFORT,
            preset=DIGEST_PRESET,
            cwd=str(ROOT),
        )
        session_id = str(created["sessionId"])
        log.info(
            "Memory digest agent started for conversation %s (DSH %s, %s/%s, effort=%s)",
            conv.id,
            session_id,
            provider,
            model,
            DIGEST_EFFORT,
        )

        parts: list[str] = []
        ready = asyncio.Event()
        finished = asyncio.Event()
        errors: list[str] = []

        async def _pump() -> None:
            try:
                async for ev in dsh.stream_events(session_id, stop):
                    etype = str(ev.get("type") or "")
                    if etype == "bridge.ready":
                        ready.set()
                    elif etype == "assistant.delta":
                        parts.append(str(ev.get("delta") or ""))
                    elif etype == "agent.error":
                        errors.append(str(ev.get("message") or "记忆沉淀代理出错"))
                        finished.set()
                        return
                    elif etype == "turn.end":
                        finished.set()
                        return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - surfaced through `errors`
                errors.append(str(exc))
                finished.set()
            finally:
                finished.set()

        pump = asyncio.create_task(_pump())
        await asyncio.wait_for(ready.wait(), timeout=15.0)
        await dsh.send_prompt(session_id, text=build_digest_prompt(conv, transcript), mode="followup")
        await asyncio.wait_for(finished.wait(), timeout=DIGEST_TIMEOUT_S)

        if errors:
            raise RuntimeError(errors[0])
        summary = "".join(parts).strip()
        conv.memory = {
            "status": "done",
            "ts": time.time(),
            "text": (summary or "（代理未返回文字说明）")[:4000],
            "agent": DIGEST_PRESET,
            "model": f"{provider}/{model}",
            "effort": DIGEST_EFFORT,
        }
        store.save(conv)
        log.info("Memory digest finished for conversation %s: %s", conv.id, summary[:160] or "(no text)")
    except Exception as exc:  # noqa: BLE001 - recorded on the conversation
        conv.memory = {"status": "error", "ts": time.time(), "error": str(exc)[:400]}
        store.save(conv)
        log.warning("Memory digest failed for conversation %s: %s", conv.id, exc)
    finally:
        stop.set()
        if pump is not None and not pump.done():
            pump.cancel()
            try:
                await pump
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if session_id:
            await dsh.dispose_session(session_id)
