"""Local Qwen-Audio-Jev-Tiny Q8 Acoustic Analyzer + Favorite-City L1 Fast Skills + Universal Weather.

Balanced hybrid design:
  1. Jev Q8 (`127.0.0.1:9882`, GPU) focuses on pure acoustic decisions:
     - Emotion recognition (injected into LLM only when non-neutral & confidence >= 0.85)
     - Active-window engagement gate (binary `noul`, drops high-confidence passive fillers)
     - On-demand binary location-mention check (`noul`, ~20ms) when checking whether an
       unlisted place name (e.g. 海淀区 / 东京 / 九寨沟) was spoken so L1 never misreports
       the default city.
  2. L1 Zero-LLM Fast Broadcast (configurable up to 5 favorite cities, default: 北京/上海):
     - Explicit current time/date
     - Straightforward weather / umbrella / temperature questions for favorite cities (prewarmed
       10-min cache -> 0ms lookup + 0ms LLM, broadcasts full common weather parameters)
  3. Universal Agent Tool Fallback:
     - Any other place worldwide (海淀区, 西湖区, 东京, etc.) or high-custom questions
       (sunscreen, drying quilts, sunshine tomorrow, planning) go cleanly to foreground Agent
       with native `get_weather(location, latitude, longitude)` & `set_timer` tools.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import io
import json
import logging
import re
import time
import wave
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

log = logging.getLogger("voice-agent.jev")

JEV_BASE_URL = "http://127.0.0.1:9882"
JEV_MODEL_ID = "qwen-audio-jev"
MAX_FAVORITE_CITIES = 5

_jev_http: httpx.AsyncClient | None = None
_weather_http: httpx.AsyncClient | None = None


def _get_jev_http() -> httpx.AsyncClient:
    global _jev_http
    if _jev_http is None or _jev_http.is_closed:
        _jev_http = httpx.AsyncClient(
            timeout=httpx.Timeout(3.0, connect=1.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _jev_http


async def close_jev_clients() -> None:
    global _jev_http, _weather_http
    for client in (_jev_http, _weather_http):
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
    _jev_http = None
    _weather_http = None


def _get_weather_http() -> httpx.AsyncClient:
    global _weather_http
    if _weather_http is None or _weather_http.is_closed:
        _weather_http = httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=2.5),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _weather_http


_JEV_EMOTION_CRITERIA = json.dumps(
    ["Happy", "Sad", "Angry", "Neutral", "Surprised", "Anxious"],
    ensure_ascii=False,
)
_JEV_EMOTION_MAP = {
    "Happy": "开心",
    "Sad": "低落",
    "Angry": "生气",
    "Neutral": "平静",
    "Surprised": "惊讶",
    "Anxious": "紧张",
}

_ENGAGED_QUESTION = (
    "说话人是在明确向AI语音助手提问、下达指令或对话吗？"
    "而不是在和身边的人说话、自言自语、说无意义的碎词或环境杂音？"
)

_MENTIONS_LOCATION_QUESTION = (
    "Does the speaker explicitly mention a specific city, district, county, province, "
    "country, or place name in this audio?"
)

_EXIT_INTENT_QUESTION = "说话人当前的意图最符合哪一项？"
_EXIT_INTENT_CHOICE = "结束语音对话，让助手退下、再见、休眠待机或切回时钟界面"
_EXIT_INTENT_CRITERIA = json.dumps(
    [
        _EXIT_INTENT_CHOICE,
        "暂停、停止或控制音乐播放",
        "向助手提问、聊天、查时间天气或调节音量亮度",
        "播放音乐或音频",
    ],
    ensure_ascii=False,
)


@dataclass
class JevAnalysis:
    emotion: str | None = None
    emotion_raw: str | None = None
    emotion_prob: float = 0.0
    emotion_probs: dict[str, float] = field(default_factory=dict)
    engaged_prob: float = 1.0
    wav_b64: str = ""
    elapsed_ms: int = 0


@dataclass
class FastSkillResult:
    skill: str
    reply: str
    action: dict[str, Any] | None = None


async def check_jev_health() -> dict[str, Any]:
    try:
        r = await _get_jev_http().get(f"{JEV_BASE_URL}/health", timeout=1.2)
        if r.status_code == 200:
            return {"available": True, **r.json()}
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {"available": False}


def _pcm_f32_to_wav_b64(samples_f32: np.ndarray, sample_rate: int = 16000) -> str:
    clipped = np.clip(samples_f32, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(i16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _run_jev_task(wav_b64: str, question: str, options: dict[str, Any]) -> dict[str, Any] | None:
    payload = {
        "model": JEV_MODEL_ID,
        "request": {
            "audio_base64": wav_b64,
            "text": question,
            "options": options,
        },
    }
    r = await _get_jev_http().post(f"{JEV_BASE_URL}/v1/tasks/run", json=payload)
    if r.status_code != 200:
        return None
    data = r.json()
    return (
        (data.get("custom_schema_output") or {})
        .get("data", {})
        .get("answers", {})
        .get("q1")
    )


async def analyze_audio_jev(samples_f32: np.ndarray, sample_rate: int = 16000) -> JevAnalysis | None:
    """Run pure acoustic analysis (emotion + binary engagement) on local Jev Q8 CUDA server."""
    if samples_f32.size < 1600:
        return None
    t0 = time.perf_counter()
    try:
        wav_b64 = _pcm_f32_to_wav_b64(samples_f32, sample_rate=sample_rate)
        emo_ans, eng_ans = await asyncio.gather(
            _run_jev_task(
                wav_b64,
                "What is the speaker's emotion?",
                {"decision_type": "choice", "criteria": _JEV_EMOTION_CRITERIA},
            ),
            _run_jev_task(
                wav_b64,
                _ENGAGED_QUESTION,
                {"decision_type": "noul"},
            ),
        )
    except Exception as exc:
        log.debug("Jev server unavailable (%s), skipping acoustic analysis", exc)
        return None

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emo_choice = str(emo_ans.get("choice")) if (emo_ans and emo_ans.get("choice")) else None
    emo_probs = {str(k): float(v) for k, v in ((emo_ans or {}).get("probabilities") or {}).items()}
    emo_prob = emo_probs.get(emo_choice or "", 0.0) if emo_choice else 0.0
    emo_cn = _JEV_EMOTION_MAP.get(emo_choice or "")
    engaged_prob = float(eng_ans.get("noul", 1.0)) if (eng_ans and "noul" in eng_ans) else 1.0

    return JevAnalysis(
        emotion=emo_cn,
        emotion_raw=emo_choice,
        emotion_prob=emo_prob,
        emotion_probs=emo_probs,
        engaged_prob=engaged_prob,
        wav_b64=wav_b64,
        elapsed_ms=elapsed_ms,
    )


async def jev_mentions_location(jev: JevAnalysis | None) -> float | None:
    """On-demand ~20ms binary check: did the audio mention an explicit location name?"""
    if jev is None or not jev.wav_b64:
        return None
    try:
        ans = await _run_jev_task(
            jev.wav_b64,
            _MENTIONS_LOCATION_QUESTION,
            {"decision_type": "noul"},
        )
        if ans and "noul" in ans:
            return float(ans["noul"])
    except Exception as exc:
        log.debug("Jev location check failed: %s", exc)
    return None


async def jev_classify_exit_voice(jev: JevAnalysis | None) -> tuple[bool, float] | None:
    """On-demand ~20ms acoustic 4-way classification: is the speaker asking to exit voice mode / return to clock?"""
    if jev is None or not jev.wav_b64:
        return None
    try:
        ans = await _run_jev_task(
            jev.wav_b64,
            _EXIT_INTENT_QUESTION,
            {"decision_type": "choice", "criteria": _EXIT_INTENT_CRITERIA},
        )
        if ans:
            choice = str(ans.get("choice") or "")
            probs = ans.get("probabilities") or {}
            exit_prob = float(probs.get(_EXIT_INTENT_CHOICE, 0.0))
            return (choice == _EXIT_INTENT_CHOICE, exit_prob)
    except Exception as exc:
        log.debug("Jev exit-voice check failed: %s", exc)
    return None


def should_ignore_utterance(
    text: str,
    jev: JevAnalysis | None,
    *,
    ignore_enabled: bool = True,
    ignore_threshold: float = 0.45,
) -> bool:
    """Drop utterances when Jev judges the speaker is not addressing the AI assistant.

    Applies across all utterance lengths (no >10-char bypass), using a slightly stricter
    threshold for longer sentences and explicit assistant wake-name utterances so genuine
    long requests or direct '小智' calls are preserved while side-talk/noise is dropped.
    """
    if not ignore_enabled or jev is None:
        return False
    clean = re.sub(r"[\s，。！？!?,.、；：…~—\-“”\"'\n\t]+", "", text or "")
    thr = float(ignore_threshold)
    if len(clean) > 10:
        thr = min(0.85, thr + 0.10)
    if "小智" in clean:
        thr = min(0.90, thr + 0.25)
    ignore_prob = 1.0 - float(jev.engaged_prob)
    return ignore_prob >= thr


# ---------------------------------------------------------------------------
# Coordinate-Driven Weather Service + Favorite-City L1 Fast Broadcast
# ---------------------------------------------------------------------------

_WMO_CN: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "有雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小雨",
    55: "中度毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}

# Built-in exact coordinates for common cities (others auto-resolved on prewarm)
_KNOWN_FAVORITE_COORDS: dict[str, tuple[float, float]] = {
    "北京": (39.9042, 116.4074),
    "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644),
    "深圳": (22.5431, 114.0579),
    "杭州": (30.2741, 120.1551),
    "成都": (30.5728, 104.0668),
    "南京": (32.0603, 118.7969),
    "苏州": (31.2989, 120.5853),
    "武汉": (30.5928, 114.3055),
    "西安": (34.3416, 108.9398),
    "重庆": (29.4316, 106.9123),
}

_WEATHER_CACHE_TTL_S = 600.0
_weather_raw_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_favorite_coords_cache: dict[str, tuple[float, float]] = dict(_KNOWN_FAVORITE_COORDS)
_default_weather_snapshot: dict[str, tuple[float, str]] = {}
_WEEKDAY_CN = ("一", "二", "三", "四", "五", "六", "日")


def normalize_favorite_cities(
    favorite_cities: list[str] | None,
    default_city: str = "北京",
) -> list[str]:
    """Ensure default_city is included and total favorite cities <= 5."""
    dc = (default_city or "北京").strip() or "北京"
    out: list[str] = [dc]
    for c in (favorite_cities or ["北京", "上海"]):
        name = str(c or "").strip().rstrip("市")
        if name and name not in out:
            out.append(name)
        if len(out) >= MAX_FAVORITE_CITIES:
            break
    return out[:MAX_FAVORITE_CITIES]


def _wind_kmh_to_cn(kmh: float) -> str:
    if kmh < 6:
        return "微风"
    if kmh < 12:
        return "2级轻风"
    if kmh < 20:
        return "3级微风"
    if kmh < 29:
        return "4级和风"
    if kmh < 39:
        return "5级清风"
    if kmh < 50:
        return "6级强风"
    return "7级以上大风"


def _uv_to_cn(uv: float) -> str:
    if uv < 3:
        return "弱"
    if uv < 6:
        return "中等"
    if uv < 8:
        return "较强"
    if uv < 11:
        return "很强"
    return "极强"


async def _fetch_weather_raw(latitude: float, longitude: float) -> dict[str, Any] | None:
    cache_key = f"{latitude:.2f},{longitude:.2f}"
    now = time.monotonic()
    cached = _weather_raw_cache.get(cache_key)
    if cached and (now - cached[0]) < _WEATHER_CACHE_TTL_S:
        return cached[1]
    try:
        r = await _get_weather_http().get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(float(latitude), 4),
                "longitude": round(float(longitude), 4),
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m,cloud_cover",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,sunshine_duration,wind_speed_10m_max",
                "timezone": "auto",
                "forecast_days": 3,
            },
        )
        if r.status_code != 200:
            return None
        data = r.json()
        _weather_raw_cache[cache_key] = (now, data)
        return data
    except Exception as exc:
        log.warning("Open-Meteo fetch failed (%.3f,%.3f): %s", latitude, longitude, exc)
        return None


async def _resolve_favorite_coords(city: str) -> tuple[float, float] | None:
    clean = city.strip().rstrip("市")
    if clean in _favorite_coords_cache:
        return _favorite_coords_cache[clean]
    q = clean.rstrip("市区县") or clean
    try:
        r = await _get_weather_http().get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": 1, "language": "zh", "format": "json"},
        )
        if r.status_code == 200:
            res = (r.json() or {}).get("results") or []
            if res:
                coords = (float(res[0]["latitude"]), float(res[0]["longitude"]))
                _favorite_coords_cache[clean] = coords
                return coords
    except Exception:
        pass
    return None


def _display_weather_number(value: Any, low: float, high: float) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(n) if low <= n <= high else None


def cached_display_weather(city: str) -> dict[str, Any]:
    """Project the existing prewarmed cache, without geocoding or doing network I/O."""
    city = str(city or "").strip()
    out = {"city": city, "status": "unavailable", "summary": "", "temp_c": None,
           "weather_code": None, "age_s": None, "feels_like_c": None, "humidity_pct": None}
    coords = _favorite_coords_cache.get(city.rstrip("市"))
    if not coords:
        return out
    cached = _weather_raw_cache.get(f"{coords[0]:.2f},{coords[1]:.2f}")
    if not cached:
        return out
    age = max(0, int(time.monotonic() - cached[0]))
    if age >= 6 * 3600:
        return out
    current = cached[1].get("current")
    if not isinstance(current, dict):
        return out
    temp = _display_weather_number(current.get("temperature_2m"), -120, 100)
    code = _display_weather_number(current.get("weather_code"), 0, 99)
    if temp is None:
        return out
    # Do not substitute the measured air temperature for the feels-like temperature.
    return {**out, "status": "fresh" if age < 1200 else "stale",
            "summary": _WMO_CN.get(code, "天气"), "temp_c": temp,
            "weather_code": code, "age_s": age,
            "feels_like_c": _display_weather_number(current.get("apparent_temperature"), -120, 100),
            "humidity_pct": _display_weather_number(current.get("relative_humidity_2m"), 0, 100)}


def format_weather_summary(location: str, data: dict[str, Any]) -> str:
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    t_maxs = daily.get("temperature_2m_max") or []
    t_mins = daily.get("temperature_2m_min") or []
    rain_probs = daily.get("precipitation_probability_max") or []
    uv_maxs = daily.get("uv_index_max") or []
    sun_secs = daily.get("sunshine_duration") or []
    wind_maxs = daily.get("wind_speed_10m_max") or []

    lines = [f"地点：{location}"]
    if cur:
        cur_desc = _WMO_CN.get(int(cur.get("weather_code", 0)), "多云")
        cur_t = float(cur.get("temperature_2m", 0))
        app_t = float(cur.get("apparent_temperature", cur_t))
        hum = int(round(float(cur.get("relative_humidity_2m", 0))))
        cloud = int(round(float(cur.get("cloud_cover", 0))))
        w_kmh = float(cur.get("wind_speed_10m", 0))
        lines.append(
            f"当前：{cur_desc}，{cur_t:.1f}°C（体感{app_t:.1f}°C），湿度{hum}%，云量{cloud}%，{_wind_kmh_to_cn(w_kmh)}({w_kmh:.0f}km/h)"
        )

    day_names = ("今天", "明天", "后天")
    for idx in range(min(3, len(codes))):
        d_tag = day_names[idx] if idx < len(day_names) else (dates[idx] if idx < len(dates) else f"第{idx+1}天")
        desc = _WMO_CN.get(int(codes[idx]), "多云")
        t_lo = float(t_mins[idx]) if idx < len(t_mins) else 0.0
        t_hi = float(t_maxs[idx]) if idx < len(t_maxs) else 0.0
        rain_p = int(rain_probs[idx]) if idx < len(rain_probs) else 0
        uv = float(uv_maxs[idx]) if idx < len(uv_maxs) else 0.0
        sun_h = (float(sun_secs[idx]) / 3600.0) if idx < len(sun_secs) else 0.0
        w_max = float(wind_maxs[idx]) if idx < len(wind_maxs) else 0.0
        lines.append(
            f"{d_tag}：{desc}，{t_lo:.0f}~{t_hi:.0f}°C，降水概率{rain_p}%，紫外线{uv:.1f}({_uv_to_cn(uv)})，日照{sun_h:.1f}h，最大风{_wind_kmh_to_cn(w_max)}"
        )
    return "\n".join(lines)


def _format_spoken_weather(city: str, data: dict[str, Any], day_idx: int) -> str | None:
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    codes = daily.get("weather_code") or []
    t_maxs = daily.get("temperature_2m_max") or []
    t_mins = daily.get("temperature_2m_min") or []
    rain_probs = daily.get("precipitation_probability_max") or []
    uv_maxs = daily.get("uv_index_max") or []
    wind_maxs = daily.get("wind_speed_10m_max") or []

    if day_idx == 0 and cur:
        cur_t = int(round(float(cur.get("temperature_2m", 0))))
        app_t = int(round(float(cur.get("apparent_temperature", cur_t))))
        hum = int(round(float(cur.get("relative_humidity_2m", 0))))
        wind_desc = _wind_kmh_to_cn(float(cur.get("wind_speed_10m", 0)))
        cur_desc = _WMO_CN.get(int(cur.get("weather_code", 0)), "多云")
        rain_p = int(rain_probs[0]) if rain_probs else 0
        t_lo = int(round(float(t_mins[0]))) if t_mins else cur_t
        t_hi = int(round(float(t_maxs[0]))) if t_maxs else cur_t
        uv_desc = _uv_to_cn(float(uv_maxs[0]) if uv_maxs else 0.0)
        tip = (
            f"降水概率{rain_p}%，出门建议带伞"
            if (rain_p >= 50 or "雨" in cur_desc)
            else (f"降水概率{rain_p}%，带把伞更稳妥" if rain_p >= 20 else f"降水概率{rain_p}%，基本不用带伞")
        )
        return f"{city}现在{cur_desc}，{cur_t}度，体感{app_t}度；今天气温{t_lo}到{t_hi}度，湿度{hum}%，{wind_desc}，紫外线{uv_desc}，{tip}。"

    if day_idx < len(codes) and day_idx < len(t_maxs) and day_idx < len(t_mins):
        day_label = "明天" if day_idx == 1 else "后天"
        desc = _WMO_CN.get(int(codes[day_idx]), "多云")
        t_lo = int(round(float(t_mins[day_idx])))
        t_hi = int(round(float(t_maxs[day_idx])))
        rain_p = int(rain_probs[day_idx]) if day_idx < len(rain_probs) else 0
        uv_desc = _uv_to_cn(float(uv_maxs[day_idx]) if day_idx < len(uv_maxs) else 0.0)
        wind_desc = _wind_kmh_to_cn(float(wind_maxs[day_idx])) if day_idx < len(wind_maxs) else "微风"
        tip = f"降水概率{rain_p}%，出门记得带伞" if (rain_p >= 50 or "雨" in desc) else f"降水概率{rain_p}%，大概率不会下雨"
        return f"{city}{day_label}{desc}，气温{t_lo}到{t_hi}度，{wind_desc}，紫外线{uv_desc}，{tip}。"
    return None


async def fetch_weather_by_coords(location: str, latitude: float, longitude: float) -> str:
    """Universal weather lookup for any coordinates worldwide (used by LLM Tool Calling)."""
    data = await _fetch_weather_raw(latitude, longitude)
    if not data:
        return f"暂时无法获取{location}的实时天气（网络超时）。"
    return format_weather_summary(location, data)


async def prewarm_favorite_weathers(
    favorite_cities: list[str] | None = None,
    default_city: str = "北京",
) -> None:
    """Prewarm weather cache for all configured favorite cities (<=5) in parallel."""
    cities = normalize_favorite_cities(favorite_cities, default_city)

    async def _one(city: str) -> None:
        coords = await _resolve_favorite_coords(city)
        if not coords:
            return
        data = await _fetch_weather_raw(coords[0], coords[1])
        if data:
            summary = format_weather_summary(city, data)
            _default_weather_snapshot[city] = (time.monotonic(), summary)

    await asyncio.gather(*(_one(c) for c in cities), return_exceptions=True)
    log.info("Prewarmed favorite-city weather cache: %s", cities)


def get_cached_default_weather(city: str = "北京") -> str:
    clean = (city or "北京").strip().rstrip("市") or "北京"
    entry = _default_weather_snapshot.get(clean)
    if entry and (time.monotonic() - entry[0]) < _WEATHER_CACHE_TTL_S * 3:
        return entry[1]
    return ""


# ---------------------------------------------------------------------------
# L1 Fast Local Skills (Strict Scope: Time/Date + Configured Favorite Cities)
# ---------------------------------------------------------------------------

_COMPLEX_OR_CUSTOM_RE = re.compile(
    r"(如果|假如|要是|顺便|并且|然后|帮我写|写一[个篇份段]|攻略|方案|规划|分析|对比|推荐|解释|为什么|怎么[做办写]|代码|屏幕|"
    r"防晒|紫外线|太阳|晒被|晒衣|日照|穿什么|穿衣|衣服|外套|羽绒|卫衣|短袖|适合|合适|骑车|爬山|露营|洗车|钓鱼|跑步)"
)
_DIRECT_WEATHER_RE = re.compile(r"(天气|气温|温度|几度|冷不冷|热不热|下雨|下雪|带伞|有雨)")
# Suffix/phrase guard for unlisted sub-districts or locations when no favorite city matched
_OTHER_PLACE_HINT_RE = re.compile(r"([\u4e00-\u9fff]{2,5}(?:区|县|省|市|镇|乡|村|岛|山|湖|洲|国|港|湾))")
# Allow pure local weather utterances stripped of common time/question words to have NO leftover place noun
_PURE_LOCAL_STRIP_RE = re.compile(
    r"(今天|明天|后天|现在|目前|当前|今天白天|晚上|明早|早上|下午|这边|这里|本地|家里|咱们这|我们这|"
    r"出门|出去|外面|外头|天气|气温|温度|怎么样|怎样|咋样|如何|好不好|几度|多少度|"
    r"冷不冷|冷吗|热不热|热吗|会下雨吗|下雨吗|下不下雨|有雨吗|下雪吗|要带伞吗|需要带伞吗|需不需要带伞|带伞吗|带不带伞|"
    r"帮我查一下|查一下|查查|问一下|请问|一下|的|啊|呀|呢|吗|吧|了|么|我问的是|我说|"
    r"[，。！？!?,.\s“”\"'：:])"
)


def _try_time_or_date(text: str) -> FastSkillResult | None:
    if len(text) > 20:
        return None
    ask_time = bool(re.search(r"(现在几点|几点[了啦钟]|报[个下]?时|当前时间|现在[是什么]*时间)", text))
    ask_date = bool(re.search(r"(今天几号|几月几[号日]|今天[是什么]*日期|今天星期几|今天周几|星期几|礼拜几)", text))
    if not (ask_time or ask_date):
        return None
    now = datetime.datetime.now()
    wd = _WEEKDAY_CN[now.weekday()]
    if ask_time and ask_date:
        reply = f"今天是{now.month}月{now.day}号星期{wd}，现在是{now.hour}点{now.minute:02d}分。"
    elif ask_time:
        reply = f"现在是{now.hour}点{now.minute:02d}分。"
    else:
        reply = f"今天是{now.year}年{now.month}月{now.day}号，星期{wd}。"
    return FastSkillResult(skill="time", reply=reply)


async def try_favorite_fast_skill(
    text: str,
    *,
    jev: JevAnalysis | None = None,
    default_city: str = "北京",
    favorite_cities: list[str] | None = None,
    fast_skills_enabled: bool = True,
) -> FastSkillResult | None:
    """L1 fast broadcast ONLY for time/date and straightforward favorite-city weather.

    Any unlisted location (e.g. 海淀区, 东京, 九寨沟) or high-custom question falls through
    cleanly to the foreground Agent + native Tool Calling.
    """
    if not fast_skills_enabled or not text or len(text) > 24:
        return None
    if _COMPLEX_OR_CUSTOM_RE.search(text):
        return None

    t_res = _try_time_or_date(text)
    if t_res is not None:
        return t_res

    if not _DIRECT_WEATHER_RE.search(text):
        return None

    cities = normalize_favorite_cities(favorite_cities, default_city)
    matched_city: str | None = None
    for c in sorted(cities, key=len, reverse=True):
        if c in text:
            matched_city = c
            break

    # Even if a favorite city matched (e.g. "北京海淀区"), if a sub-district is named, let Agent handle it precisely
    if matched_city is not None:
        sub_m = re.search(r"[\u4e00-\u9fff]{2,4}(?:区|县|镇)", text)
        if sub_m:
            return None
        target_city = matched_city
    else:
        # No favorite city named -> ONLY default to `default_city` if NO other place name is present!
        if _OTHER_PLACE_HINT_RE.search(text):
            return None
        leftover = _PURE_LOCAL_STRIP_RE.sub("", text)
        if len(leftover) >= 2:
            # Leftover unknown noun (e.g. "东京", "海淀", "九寨沟", "三亚") -> let Agent call get_weather!
            log.info("L1 Weather skipped (possible unlisted place %r in %r) -> Agent", leftover, text)
            return None
        # Extra Jev acoustic guard (~20ms): if Jev hears a place name, hand off to Agent
        loc_prob = await jev_mentions_location(jev)
        if loc_prob is not None and loc_prob >= 0.55:
            log.info("L1 Weather skipped (JEV mentions_location=%.2f) -> Agent", loc_prob)
            return None
        target_city = cities[0]

    coords = await _resolve_favorite_coords(target_city)
    if not coords:
        return None
    data = await _fetch_weather_raw(coords[0], coords[1])
    if not data:
        return None

    day_idx = 2 if "后天" in text else (1 if "明天" in text else 0)
    reply = _format_spoken_weather(target_city, data, day_idx)
    if not reply:
        return None
    return FastSkillResult(skill="weather", reply=reply)


# ---------------------------------------------------------------------------
# L1 Jev-Backed Sleep White-Noise Trigger + Music / Device Fast Controls
# ---------------------------------------------------------------------------

_EXIT_EXCLUDE_RE = re.compile(
    r"(音乐|白噪|歌|音量|声音|亮度|屏幕|天气|几点|提醒|闹钟|查一下|帮我|"
    r"怎么|为什么|能不能|可以吗|哪里|如何|什么|几|多少|吗$|\?$|？$)"
)
_EXIT_STRONG_RE = re.compile(
    r"(退下|退出(?:语音|对话|聊天|交互|吧|了)?|结束(?:语音|对话|聊天|交互)|"
    r"切回时钟|回到时钟|回时钟|时钟界面|返回时钟|回主界面|回到主界面|回桌面|回到桌面|"
    r"回待机|回去待机|进入待机|待机吧|去待机|休眠吧|去休眠|进入休眠|"
    r"拜拜|再见|88|不聊了|不用聊了|别聊了|不需要你了|别说了|闭嘴|退了吧|散了吧|跪安|回去吧)"
)
_EXIT_SOFT_RE = re.compile(
    r"(没事了|没别的事|没啥事|先这样|就这样|不用了|没你事|"
    r"你(?:先)?休息|去休息|休息吧|歇着吧|歇会吧|晚安)"
)


async def try_exit_voice_fast_skill(
    text: str,
    *,
    jev: JevAnalysis | None = None,
    fast_skills_enabled: bool = True,
) -> FastSkillResult | None:
    """L1 Jev-verified fast path for exiting voice interaction and returning to the standby clock screen."""
    if not fast_skills_enabled or not text or len(text) > 22:
        return None
    clean = re.sub(r"[\s，。！？!?,.、；：…~—\-“”\"'\n\t]+", "", text)
    if not clean or _MULTI_CLAUSE_GUARD_RE.search(clean) or _EXIT_EXCLUDE_RE.search(clean):
        return None

    has_strong = bool(_EXIT_STRONG_RE.search(clean))
    has_soft = bool(_EXIT_SOFT_RE.search(clean))
    if not (has_strong or has_soft):
        return None

    # Guard soft dismissal against statements about the user resting (e.g. "终于可以休息了")
    if not has_strong and re.search(r"(终于|我可以|我要|我想)", clean) and not re.search(r"(你|小智)", clean):
        return None

    if jev is not None and jev.wav_b64:
        cls = await jev_classify_exit_voice(jev)
        if cls is not None:
            is_top, exit_prob = cls
            min_prob = 0.48 if has_strong else 0.60
            matched = is_top and exit_prob >= min_prob
            log.info(
                "JEV exit_voice check: top=%s prob=%.2f min=%.2f matched=%s text=%r",
                is_top,
                exit_prob,
                min_prob,
                matched,
                text,
            )
            if not matched:
                return None
    elif not has_strong:
        # Without Jev audio verification (typed text / Jev offline), only allow explicit exit commands
        return None

    if re.search(r"(时钟|待机|主界面|桌面)", clean):
        reply = "好的，这就切回时钟界面啦。"
    elif "晚安" in clean:
        reply = "晚安，我就先退下啦。"
    else:
        reply = "好的，我就先退下啦。"
    return FastSkillResult(
        skill="exit_voice",
        reply=reply,
        action={"type": "exit_voice"},
    )


_MULTI_CLAUSE_GUARD_RE = re.compile(r"(然后|顺便|并且|再帮我|还要|同时|为什么|怎么|能不能|可以吗|吗$|\?$)")
_POLITE_PREFIX_RE = re.compile(r"^(?:好的?|行|嗯|请|麻烦|帮我|给我|小智|现在|先|把)+")
_TRAILING_PARTICLE_RE = re.compile(r"(?:吧|了|呀|啊|呢|哦|一下|下)+$")

_MUSIC_TARGET = r"(?:(?:刚才|之前|现在)的?)?(?:这首|那首|当前)?(?:音乐|歌|歌曲|白噪音|白噪声|声音|播放)"


def try_music_control_fast_skill(
    text: str,
    *,
    fast_skills_enabled: bool = True,
) -> FastSkillResult | None:
    """L1 0ms fast path for straightforward music playback controls (pause/stop/resume/next/prev)."""
    if not fast_skills_enabled or not text or len(text) > 22:
        return None
    clean = re.sub(r"[\s，。！？!?,.、；：…~—\-“”\"'\n\t]+", "", text)
    if not clean or _MULTI_CLAUSE_GUARD_RE.search(clean):
        return None
    if re.search(r"(音量|声音大|声音小|大声|小声|亮度|屏幕)", clean):
        return None

    core = _TRAILING_PARTICLE_RE.sub("", _POLITE_PREFIX_RE.sub("", clean))
    core = _TRAILING_PARTICLE_RE.sub("", core)
    if not core:
        return None

    if re.fullmatch(rf"(?:暂停(?:播放|音乐|歌|歌曲|白噪音|白噪声)?|{ _MUSIC_TARGET }暂停)", core):
        return FastSkillResult(
            skill="music_control",
            reply="好的，音乐暂停了。",
            action={"type": "music_control", "action": "pause"},
        )
    if re.fullmatch(
        rf"(?:(?:停止|停掉|停下|关掉|关闭|关|别放|不要放|不用放|不听)(?:播放|音乐|歌|歌曲|白噪音|白噪声)?|"
        rf"{_MUSIC_TARGET}(?:停止|停掉|停|关掉|关闭|关|别放|不要放|不听))",
        core,
    ):
        # Never catch plain single-char "关"/"停" without object unless explicit "别放"/"不听"
        if core in ("关", "停", "关闭", "关掉"):
            return None
        return FastSkillResult(
            skill="music_control",
            reply="好的，已停止播放。",
            action={"type": "music_control", "action": "stop"},
        )
    resume_target = rf"(?:{_MUSIC_TARGET}|(?:刚才|之前)的?(?:这首|那首))"
    if re.fullmatch(
        rf"(?:(?:继续|恢复|接着)(?:(?:播(?:放)?|放|听){resume_target}?|{resume_target})|"
        rf"{_MUSIC_TARGET}(?:继续|恢复|接着)(?:播(?:放)?|放)?)",
        core,
    ):
        return FastSkillResult(
            skill="music_control",
            reply="好的，继续播放。",
            action={"type": "music_control", "action": "play"},
        )
    if re.fullmatch(r"(?:(?:播|放|切到?|换|跳到?)?下一首歌?|切歌|换一首歌?|跳过这首歌?)", core):
        return FastSkillResult(
            skill="music_control",
            reply="好，切到下一首。",
            action={"type": "music_control", "action": "next"},
        )
    if re.fullmatch(r"(?:(?:播|放|切到?|回到?|换回?)?上一首歌?)", core):
        return FastSkillResult(
            skill="music_control",
            reply="好，切回上一首。",
            action={"type": "music_control", "action": "previous"},
        )
    return None


_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def parse_chinese_int_0_100(raw: str) -> int | None:
    """Parse an Arabic or Chinese integer in 0..100 (e.g. '85', '百分之八十五', '一半', '十')."""
    s = (raw or "").strip().replace("%", "").replace("％", "")
    if s.startswith("百分之"):
        s = s[3:]
    if not s:
        return None
    if s == "一半":
        return 50
    if re.fullmatch(r"\d{1,3}", s):
        val = int(s)
        return val if 0 <= val <= 100 else None
    if s in ("一百", "百"):
        return 100
    if len(s) == 1 and s in _CN_DIGITS:
        return _CN_DIGITS[s]
    if "十" in s:
        parts = s.split("十", 1)
        left, right = parts[0], parts[1]
        tens = 1 if left == "" else _CN_DIGITS.get(left)
        ones = 0 if right == "" else _CN_DIGITS.get(right)
        if tens is not None and ones is not None:
            val = tens * 10 + ones
            return val if 0 <= val <= 100 else None
    # Two consecutive spoken digits like "八五" -> 85
    if len(s) == 2 and s[0] in _CN_DIGITS and s[1] in _CN_DIGITS:
        return _CN_DIGITS[s[0]] * 10 + _CN_DIGITS[s[1]]
    return None


_NUM_TOKEN_RE = re.compile(r"(?:百分之)?(?:\d{1,3}|一百|[一二两三四五六七八九]?十[一二三四五六七八九]?|[零〇一二两三四五六七八九]{1,2}|一半)[%％]?")


def parse_device_control_command(
    text: str,
    *,
    fast_skills_enabled: bool = True,
) -> dict[str, Any] | None:
    """Parse straightforward ESP32 device volume / brightness commands for 0-LLM L1 execution."""
    if not fast_skills_enabled or not text or len(text) > 22:
        return None
    clean = re.sub(r"[\s，。！？!?,.、；：…~—\-“”\"'\n\t]+", "", text)
    if not clean or _MULTI_CLAUSE_GUARD_RE.search(clean):
        return None
    if re.search(r"(多少|几度|几点|为什么|怎么这么|啥|好听|看一眼|看看|看一下)", clean):
        return None

    # ── Volume ────────────────────────────────────────────────────────────────
    has_vol_noun = bool(re.search(r"(音量|声音|声儿|量调到|量调大|量调小|量调高|量调低|大声|小声|静音)", clean))
    if has_vol_noun and not re.search(r"(亮度|屏幕|背光)", clean):
        m_set = re.search(rf"(?:调到|设为|设成|开到|改成|放到|调成|调至)({_NUM_TOKEN_RE.pattern})", clean)
        if m_set:
            val = parse_chinese_int_0_100(m_set.group(1))
            if val is not None:
                return {"target": "volume", "mode": "set", "value": val}
        if re.search(r"(最大|最高|拉满|开满|满格)", clean):
            return {"target": "volume", "mode": "set", "value": 100}
        if re.search(r"(静音|关掉声音|关闭声音|声音关掉|没声音)", clean):
            return {"target": "volume", "mode": "set", "value": 0}
        if re.search(r"(最小|最低)", clean):
            return {"target": "volume", "mode": "set", "value": 10}
        if re.search(r"(调大|调高|加大|提高|增高|增大|大一[点些]|高一[点些]|响一[点些]|大声[点些一]?|声儿?大)", clean):
            return {"target": "volume", "mode": "delta", "value": 15}
        if re.search(r"(调小|调低|减小|降低|小一[点些]|低一[点些]|轻一[点些]|小声[点些一]?|声儿?小)", clean):
            return {"target": "volume", "mode": "delta", "value": -15}

    # ── Screen Brightness ─────────────────────────────────────────────────────
    has_bright_noun = bool(re.search(r"(亮度|屏幕|背光)", clean))
    if has_bright_noun and re.search(r"(亮|暗|调到|调成|调高|调低|设为|设成|最大|最高|最小|最低|一半|\d)", clean):
        m_set = re.search(rf"(?:调到|设为|设成|开到|改成|调成|调至)({_NUM_TOKEN_RE.pattern})", clean)
        if m_set:
            val = parse_chinese_int_0_100(m_set.group(1))
            if val is not None:
                return {"target": "brightness", "mode": "set", "value": val}
        if re.search(r"(最亮|最大|最高|拉满|开满)", clean):
            return {"target": "brightness", "mode": "set", "value": 100}
        if re.search(r"(最暗|最小|最低)", clean):
            return {"target": "brightness", "mode": "set", "value": 10}
        if re.search(r"(调亮|增亮|调高|亮一[点些]|高一[点些])", clean):
            return {"target": "brightness", "mode": "delta", "value": 20}
        if re.search(r"(调暗|降暗|调低|暗一[点些]|低一[点些])", clean):
            return {"target": "brightness", "mode": "delta", "value": -20}

    return None
