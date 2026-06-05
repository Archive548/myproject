from typing import Optional
import os
import uuid
import contextvars
import asyncio
import threading
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API")
AMAP_API_KEY = os.getenv("AMAP_API_KEY")

# ---- 请求级状态：用 contextvars 替代全局变量，确保多用户并发隔离 ----
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")
_last_rag_context_var: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "last_rag_context", default=None
)
_knowledge_tool_calls_var: contextvars.ContextVar[int] = contextvars.ContextVar(
    "knowledge_tool_calls", default=0
)
_rag_step_queue_var: contextvars.ContextVar = contextvars.ContextVar(
    "rag_step_queue", default=None
)
_rag_step_loop_var: contextvars.ContextVar = contextvars.ContextVar(
    "rag_step_loop", default=None
)

# contextvars 在 run_in_executor 的 copy_context 中**可读但不可写回**。
# 因此用模块级 dict（按请求 ID 隔离）作为跨线程回传通道。
# 请求 ID 存于 contextvar，worker 线程可通过 copy_context 读到。
_store_lock = threading.Lock()
_rag_context_map: dict[str, dict] = {}
_rag_queue_map: dict[str, object] = {}
_rag_loop_map: dict[str, asyncio.AbstractEventLoop] = {}


def _get_request_id() -> str:
    return _request_id_var.get() or ""


def set_request_id(request_id: str) -> None:
    """为当前请求设置唯一标识，用于跨线程状态回传。"""
    _request_id_var.set(request_id)


def clear_request_id() -> None:
    """请求结束时清理该请求的跨线程状态。"""
    rid = _request_id_var.get()
    if rid:
        with _store_lock:
            _rag_context_map.pop(rid, None)
            _rag_queue_map.pop(rid, None)
            _rag_loop_map.pop(rid, None)


def _set_last_rag_context(context: dict):
    rid = _get_request_id()
    _last_rag_context_var.set(context)
    if rid:
        with _store_lock:
            _rag_context_map[rid] = context
        print(f"[RAG_TRACE] stored trace with {len(context.get('rag_trace', {}))} keys | rid={rid[:8]}...")
    else:
        print("[RAG_TRACE] WARNING: no request_id, trace lost!")


def get_last_rag_context(clear: bool = True) -> Optional[dict]:
    """获取最近一次 RAG 检索上下文，默认读取后清空。"""
    rid = _get_request_id()
    context = _last_rag_context_var.get()
    from_ctx = True
    if context is None and rid:
        with _store_lock:
            context = _rag_context_map.get(rid)
        from_ctx = False
    print(f"[RAG_TRACE] get_last_rag_context: found={context is not None} | from_ctx={from_ctx} | rid={rid[:8] if rid else 'none'}")
    if clear:
        _last_rag_context_var.set(None)
        if rid:
            with _store_lock:
                _rag_context_map.pop(rid, None)
    return context


def reset_tool_call_guards():
    """每轮对话开始时重置工具调用计数。"""
    _knowledge_tool_calls_var.set(0)                


def set_rag_step_queue(queue):
    """设置 RAG 步骤队列，并捕获当前事件循环以便跨线程调度。"""
    rid = _get_request_id()
    if queue:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        _rag_step_loop_var.set(loop)
        _rag_step_queue_var.set(queue)
        if rid:
            with _store_lock:
                _rag_queue_map[rid] = queue
                _rag_loop_map[rid] = loop
    else:
        _rag_step_loop_var.set(None)
        _rag_step_queue_var.set(None)
        if rid:
            with _store_lock:
                _rag_queue_map.pop(rid, None)
                _rag_loop_map.pop(rid, None)


def emit_rag_step(icon: str, label: str, detail: str = ""):
    """向队列发送一个 RAG 检索步骤。支持跨线程安全调用。"""
    queue = _rag_step_queue_var.get()
    loop = _rag_step_loop_var.get()
    from_contextvar = True
    if queue is None or loop is None:
        rid = _get_request_id()
        if rid:
            with _store_lock:
                queue = _rag_queue_map.get(rid)
                loop = _rag_loop_map.get(rid)
        from_contextvar = False
    if queue is not None and loop is not None:
        step = {"icon": icon, "label": label, "detail": detail}
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, step)
                print(f"[RAG_STEP] {icon} {label} | from_ctx={from_contextvar} | queue={type(queue).__name__}")
            else:
                print("[RAG_STEP] SKIPPED: loop is closed")
        except Exception as exc:
            print(f"[RAG_STEP] ERROR: {exc}")
    else:
        print(f"[RAG_STEP] SKIPPED: queue={queue}, loop={loop}")


def _fetch_weather_sync(location: str, extensions: str) -> str:
    """同步获取天气数据（供线程池调用）。"""
    params = {
        "key": AMAP_API_KEY,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }
    resp = requests.get(AMAP_WEATHER_API, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def _format_weather(data: dict, location: str, extensions: str) -> str:
    """将 API 返回的天气数据格式化为文本。"""
    if data.get("status") != "1":
        return f"查询失败：{data.get('info', '未知错误')}"

    if extensions == "base":
        lives = data.get("lives", [])
        if not lives:
            return f"未查询到 {location} 的天气数据"
        w = lives[0]
        return (
            f"【{w.get('city', location)} 实时天气】\n"
            f"天气状况：{w.get('weather', '未知')}\n"
            f"温度：{w.get('temperature', '未知')}℃\n"
            f"湿度：{w.get('humidity', '未知')}%\n"
            f"风向：{w.get('winddirection', '未知')}\n"
            f"风力：{w.get('windpower', '未知')}级\n"
            f"更新时间：{w.get('reporttime', '未知')}"
        )

    forecasts = data.get("forecasts", [])
    if not forecasts:
        return f"未查询到 {location} 的天气预报数据"
    f0 = forecasts[0]
    out = [f"【{f0.get('city', location)} 天气预报】", f"更新时间：{f0.get('reporttime', '未知')}", ""]
    today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
    out += [
        "今日天气：",
        f"  白天：{today.get('dayweather','未知')}",
        f"  夜间：{today.get('nightweather','未知')}",
        f"  气温：{today.get('nighttemp','未知')}~{today.get('daytemp','未知')}℃",
    ]
    return "\n".join(out)


def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """获取天气信息"""
    if not location:
        return "location参数不能为空"
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    try:
        data = _fetch_weather_sync(location, extensions)
        return _format_weather(data, location, extensions)
    except requests.exceptions.Timeout:
        return "错误：请求天气服务超时"
    except requests.exceptions.RequestException as e:
        return f"错误：天气服务请求失败 - {e}"
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search for information in the knowledge base using hybrid retrieval (dense + sparse vectors)."""
    calls = _knowledge_tool_calls_var.get()
    if calls >= 1:
        return (
            "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
            "Use the existing retrieval result and provide the final answer directly."
        )
    _knowledge_tool_calls_var.set(calls + 1)

    from .rag_pipeline import run_rag_graph

    rag_result = run_rag_graph(query)

    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    if rag_trace:
        _set_last_rag_context({"rag_trace": rag_trace})

    if not docs:
        return "No relevant documents found in the knowledge base."

    formatted = []
    for i, result in enumerate(docs, 1):
        source = result.get("filename", "Unknown")
        page = result.get("page_number", "N/A")
        text = result.get("text", "")
        formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

    return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)
