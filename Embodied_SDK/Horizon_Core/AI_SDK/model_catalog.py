"""Central model capability catalog used by runtime routing and the Web UI."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict


_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "alibaba": {
        "label": "阿里云百炼",
        "runtime_provider": "alibaba",
        "protocol": "alibaba_native",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": [
            {
                "id": "qwen3.7-plus",
                "label": "Qwen3.7 Plus",
                "recommended": True,
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "active",
                "notice": "官方推荐的视觉理解起点，支持图像、视频、工具调用和结构化输出。",
            },
            {
                "id": "qwen3.7-max",
                "label": "Qwen3.7 Max（通用别名·纯文本）",
                "inputs": ["text"],
                "outputs": ["text"],
                "structured_output": False,
                "tool_calling": True,
                "native_coordinate_space": "unknown",
                "grounding_status": "not_applicable",
                "availability": "active",
                "notice": "当前通用别名等同 qwen3.7-max-2026-05-20，仅支持文本输入，不能用于视觉理解。",
            },
            {
                "id": "qwen3.7-max-2026-06-08",
                "label": "Qwen3.7 Max 2026-06-08（视觉快照）",
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": False,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "active_snapshot",
                "notice": "该日期快照明确支持图像和视频；通用 qwen3.7-max 别名目前不会自动指向此视觉版本。",
            },
            {
                "id": "qwen3.6-flash",
                "label": "Qwen3.6 Flash",
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "active",
                "notice": "官方建议在效果稳定后用于降低视觉理解成本。",
            },
            {
                "id": "qwen3.6-plus",
                "label": "Qwen3.6 Plus",
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "active",
                "notice": "仍可使用，但新项目优先考虑 Qwen3.7 Plus 或 Qwen3.6 Flash。",
            },
            {
                "id": "qwen3-vl-plus",
                "label": "Qwen3 VL Plus",
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "active",
                "notice": "专用视觉理解模型，支持图像、视频、工具调用和结构化输出。",
            },
            {
                "id": "qwen3-vl-flash",
                "label": "Qwen3 VL Flash（将于 2026-09-08 下线）",
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "normalized_0_999",
                "grounding_status": "needs_validation",
                "availability": "sunset_scheduled",
                "sunset_date": "2026-09-08",
                "replacement": "qwen3.6-flash",
                "notice": "阿里云已公告将于 2026-09-08 00:00 下线，建议改用 qwen3.6-flash。",
            },
            {
                "id": "qwen-vl-max",
                "label": "Qwen VL Max（将于 2026-10-10 下线）",
                "legacy": True,
                "inputs": ["text", "image", "video"],
                "outputs": ["text"],
                "structured_output": False,
                "tool_calling": False,
                "native_coordinate_space": "pixel",
                "grounding_status": "current_legacy",
                "availability": "sunset_scheduled",
                "sunset_date": "2026-10-10",
                "replacement": "qwen3.7-plus",
                "notice": "阿里云已公告将于 2026-10-10 00:00 下线；现有项目应完成替代模型与坐标输出验证。",
            },
            {
                "id": "qwen-plus",
                "label": "Qwen Plus（纯文本）",
                "inputs": ["text"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "unknown",
                "grounding_status": "not_applicable",
                "availability": "active",
                "notice": "纯文本主模型，不支持图像输入。",
            },
        ],
    },
    "xiaomi": {
        "label": "小米 MiMo",
        "runtime_provider": "xiaomi_mimo",
        "protocol": "openai_compatible",
        "base_url": "https://api.xiaomimimo.com/v1",
        "models": [
            {
                "id": "mimo-v2.5",
                "label": "MiMo V2.5",
                "recommended": True,
                "inputs": ["text", "image", "video", "audio"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "unknown",
                "grounding_status": "needs_validation",
                "availability": "active",
                "notice": "小米官方当前全模态模型，支持文本、图像、视频和音频输入；空间坐标格式仍需项目实测。",
            },
            {
                "id": "mimo-v2.5-pro",
                "label": "MiMo V2.5 Pro（纯文本旗舰）",
                "inputs": ["text"],
                "outputs": ["text"],
                "structured_output": True,
                "tool_calling": True,
                "native_coordinate_space": "unknown",
                "grounding_status": "not_applicable",
                "availability": "active",
                "notice": "面向复杂推理与智能体任务的纯文本旗舰模型，不支持图像、视频或音频输入。",
            },
        ],
    },
    "custom": {
        "label": "自定义兼容接口",
        "runtime_provider": "vision_custom",
        "protocol": "openai_compatible",
        "base_url": "",
        "models": [],
    },
}


def public_model_catalog() -> Dict[str, Any]:
    """Return a JSON-safe catalog for the Web configuration page."""
    return {
        "version": 2,
        "verified_on": "2026-07-24",
        "lifecycle_notices": [
            {
                "provider": "alibaba",
                "models": ["qwen3-vl-flash"],
                "sunset_date": "2026-09-08",
                "message": "qwen3-vl-flash 将下线，建议迁移至 qwen3.6-flash。",
            },
            {
                "provider": "alibaba",
                "models": ["qwen-vl-max", "qwen-vl-plus"],
                "sunset_date": "2026-10-10",
                "message": "旧版 Qwen-VL 主线模型将下线，请提前完成迁移验证。",
            },
            {
                "provider": "xiaomi",
                "models": ["mimo-v2-pro", "mimo-v2-omni", "mimo-v2-flash", "mimo-v2-tts"],
                "sunset_date": "2026-06-30",
                "message": "MiMo V2 系列已下线，原模型名称已失效，请使用 V2.5 系列。",
            },
        ],
        "coordinate_spaces": [
            {"id": "model_default", "label": "模型默认（推荐）"},
            {"id": "pixel", "label": "像素坐标"},
            {"id": "normalized_0_1", "label": "归一化 0～1"},
            {"id": "normalized_0_999", "label": "归一化 0～999"},
        ],
        "providers": deepcopy(_PROVIDERS),
    }


def provider_channel_from_runtime(provider: str) -> str:
    value = str(provider or "").strip().lower()
    if value == "alibaba":
        return "alibaba"
    if value == "xiaomi_mimo":
        return "xiaomi"
    return "custom"


def runtime_provider_from_channel(channel: str) -> str:
    value = str(channel or "").strip().lower()
    info = _PROVIDERS.get(value) or _PROVIDERS["custom"]
    return str(info["runtime_provider"])


def resolve_model_capabilities(
    *,
    provider: str,
    model: str,
    runtime: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Resolve capabilities without scattering model-name checks through business code."""
    model_name = str(model or "").strip()
    provider_channel = provider_channel_from_runtime(provider)
    provider_info = _PROVIDERS.get(provider_channel) or {}
    match: Dict[str, Any] | None = None
    for item in provider_info.get("models", []):
        item_id = str(item.get("id") or "").strip()
        if model_name == item_id:
            match = dict(item)
            break

    result: Dict[str, Any] = {
        "provider_channel": provider_channel,
        "provider": str(provider or "").strip(),
        "model": model_name,
        "inputs": ["text"],
        "outputs": ["text"],
        "structured_output": None,
        "tool_calling": None,
        "native_coordinate_space": "unknown",
        "grounding_status": "unknown",
        "catalog_known": False,
    }
    if match:
        result.update(match)
        result["catalog_known"] = True

    runtime = runtime if isinstance(runtime, dict) else {}
    override = runtime.get("multimodal_capabilities")
    if isinstance(override, dict):
        for key in (
            "inputs",
            "outputs",
            "structured_output",
            "tool_calling",
            "native_coordinate_space",
            "grounding_status",
        ):
            if key in override:
                result[key] = deepcopy(override[key])

    return result
