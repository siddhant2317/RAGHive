from __future__ import annotations

import base64
import logging
import time
from typing import Any, Iterator, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

_raw_client = None
_vlm_client = None
_chat_llm = None
_llm_reachable: Optional[bool] = None
_vlm_reachable: Optional[bool] = None


def get_raw_openai():
    """Module-level singleton raw OpenAI client (vLLM-compatible)."""
    global _raw_client
    if _raw_client is None:
        from openai import OpenAI

        settings = get_settings()
        _raw_client = OpenAI(
            base_url=settings.local_inference_url,
            api_key=settings.local_api_key,
            timeout=60.0,
        )
    return _raw_client


def get_vlm_client():
    """Module-level singleton OpenAI client configured for Vision-Language inference."""
    global _vlm_client
    if _vlm_client is None:
        from openai import OpenAI

        settings = get_settings()
        _vlm_client = OpenAI(
            base_url=settings.effective_vlm_url,
            api_key=settings.effective_vlm_api_key,
            timeout=120.0,
        )
    return _vlm_client


def get_chat_llm():
    """Module-level singleton ChatOpenAI pointing at the shared vLLM pool."""
    global _chat_llm
    if _chat_llm is None:
        from langchain_openai import ChatOpenAI

        settings = get_settings()
        _chat_llm = ChatOpenAI(
            model=settings.gen_model_name,
            base_url=settings.local_inference_url,
            api_key=settings.local_api_key,
            temperature=0,
            timeout=90,
        )
    return _chat_llm


_LLM_PROBE_TTL_S = 30.0
_llm_checked_at = 0.0


def llm_available() -> bool:
    """Probe the inference server; cache the answer briefly.

    The result is re-checked every _LLM_PROBE_TTL_S seconds so that starting vLLM
    after the API is running is picked up without restarting the backend.
    """
    global _llm_reachable, _llm_checked_at
    now = time.monotonic()
    if _llm_reachable is not None and now - _llm_checked_at < _LLM_PROBE_TTL_S:
        return _llm_reachable
    _llm_checked_at = now
    settings = get_settings()
    try:
        import httpx

        base = settings.local_inference_url.rstrip("/")
        # Try standard OpenAI /v1/models first, then fallback to root /models
        urls = [base + "/models"]
        if base.endswith("/v1"):
            urls.append(base[:-3] + "/models")
        else:
            urls.append(base + "/v1/models")

        reachable = False
        with httpx.Client(timeout=5.0) as client:
            headers = {"Authorization": f"Bearer {settings.local_api_key}"}
            for u in urls:
                try:
                    r = client.get(u, headers=headers)
                    if r.status_code < 500:
                        reachable = True
                        break
                except Exception:
                    continue
        _llm_reachable = reachable
    except Exception:
        _llm_reachable = False
    return _llm_reachable


def is_vllm_running() -> bool:
    """Check if a local/dedicated vLLM server is reachable.

    Returns False if the current inference endpoint is a cloud provider (e.g. Groq/OpenAI)
    or if the local vLLM port (e.g. localhost:8001) is offline.
    """
    settings = get_settings()
    url = settings.local_inference_url.lower()

    # Cloud providers are not local vLLM instances
    if "groq.com" in url or "openai.com" in url or "anthropic.com" in url:
        # Check if a dedicated vLLM URL was provided for VLM
        if settings.vlm_inference_url and ("localhost" in settings.vlm_inference_url or "127.0.0.1" in settings.vlm_inference_url):
            url = settings.vlm_inference_url.lower()
            probe_url = settings.vlm_inference_url.rstrip("/")
            probe_key = settings.effective_vlm_api_key
        else:
            return False
    else:
        probe_url = settings.local_inference_url.rstrip("/")
        probe_key = settings.local_api_key

    try:
        import httpx

        urls = [probe_url + "/models"]
        if probe_url.endswith("/v1"):
            urls.append(probe_url[:-3] + "/models")
        else:
            urls.append(probe_url + "/v1/models")

        headers = {"Authorization": f"Bearer {probe_key}"}
        with httpx.Client(timeout=2.0) as client:
            for u in urls:
                try:
                    r = client.get(u, headers=headers)
                    if r.status_code < 500:
                        return True
                except Exception:
                    continue
        return False
    except Exception:
        return False


_VLM_PROBE_TTL_S = 30.0
_vlm_checked_at = 0.0


def vlm_available() -> bool:
    """Check if the VLM inference endpoint is reachable AND the configured vision model exists."""
    global _vlm_reachable, _vlm_checked_at
    now = time.monotonic()
    if _vlm_reachable is not None and now - _vlm_checked_at < _VLM_PROBE_TTL_S:
        return _vlm_reachable
    _vlm_checked_at = now

    settings = get_settings()
    if not settings.docling_extract_charts:
        _vlm_reachable = False
        return False

    try:
        import httpx

        base = settings.effective_vlm_url.rstrip("/")
        urls = [base + "/models"]
        if base.endswith("/v1"):
            urls.append(base[:-3] + "/models")
        else:
            urls.append(base + "/v1/models")

        headers = {"Authorization": f"Bearer {settings.effective_vlm_api_key}"}
        with httpx.Client(timeout=4.0) as client:
            for u in urls:
                try:
                    r = client.get(u, headers=headers)
                    if r.status_code == 200:
                        data = r.json()
                        available_models = [
                            str(m.get("id", "")).lower()
                            for m in data.get("data", [])
                            if isinstance(m, dict)
                        ]
                        target_model = settings.vlm_model_name.lower().strip()
                        # Check whether the requested vision model exists on this endpoint
                        model_found = any(
                            target_model in m or m in target_model
                            for m in available_models
                        )
                        if model_found:
                            _vlm_reachable = True
                            return True
                        else:
                            logger.info(
                                "[vlm] Vision model '%s' not found on endpoint (%s). Available: %s",
                                settings.vlm_model_name,
                                base,
                                available_models[:4],
                            )
                            _vlm_reachable = False
                            return False
                    elif r.status_code < 500:
                        # Server responds but /models not formatted as standard list
                        _vlm_reachable = True
                        return True
                except Exception:
                    continue
        _vlm_reachable = False
    except Exception:
        _vlm_reachable = False
    return _vlm_reachable


def describe_chart_image(
    image_bytes: bytes,
    caption: Optional[str] = None,
    page_no: Optional[int] = None,
) -> str:
    """Convert a cropped chart/plot/diagram image into a structured Markdown table using VLM.

    Uses OpenAI-compatible multimodal chat completions, supported natively by vLLM for
    Vision-Language models like Qwen2.5-VL-7B-Instruct.
    """
    settings = get_settings()
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    page_hint = f" on page {page_no}" if page_no else ""
    caption_hint = f" Caption / Context: {caption}." if caption else ""

    prompt_text = (
        f"You are an expert technical data analyst. Analyze this chart/figure image{page_hint}.{caption_hint}\n\n"
        "Instructions:\n"
        "1. Identify the chart type (e.g. bar chart, line graph, pie chart, architecture diagram, flow chart).\n"
        "2. Convert ALL numbers, data series, axes, legends, labels, categories, and percentages into a clean, accurate GitHub Markdown table.\n"
        "3. Provide a brief 1-2 sentence factual summary note immediately beneath the table highlighting the primary trend, takeaway, or key numbers.\n\n"
        "Output ONLY the Markdown table and the short summary note. Do NOT include conversational filler like 'Sure!' or 'Here is the analysis:'."
    )

    try:
        client = get_vlm_client()
        response = client.chat.completions.create(
            model=settings.vlm_model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64_img}"
                            },
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=900,
        )
        content = (response.choices[0].message.content or "").strip()
        if content:
            return content
    except Exception as exc:
        global _vlm_reachable
        _vlm_reachable = False
        logger.warning("VLM chart description failed (%s). Disabling VLM for remaining charts in this run.", exc)

    if caption:
        return f"| Figure / Chart | Insight |\n| --- | --- |\n| {caption} | Visual data extracted from document page {page_no or 'N/A'}. |"
    return f"| Visual Evidence | Page {page_no or 'N/A'} |\n| --- | --- |\n| Graphic / Diagram | Visual data extracted from document. |"


def chat_complete(system: str, user: str, *, temperature: float = 0.0, max_tokens: Optional[int] = 1000) -> str:
    settings = get_settings()
    client = get_raw_openai()
    response = client.chat.completions.create(
        model=settings.gen_model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def chat_stream(system: str, user: str, *, temperature: float = 0.0, max_tokens: Optional[int] = 1000) -> Iterator[str]:
    settings = get_settings()
    client = get_raw_openai()
    stream = client.chat.completions.create(
        model=settings.gen_model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def parse_json_list(text: str) -> list[Any]:
    import json
    import re

    content = text.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content).strip()
        if content.endswith("```"):
            content = content[:-3].strip()
    try:
        data = json.loads(content)
        return data if isinstance(data, list) else []
    except Exception:
        match = re.search(r"\[.*\]", content, re.S)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, list) else []
        except Exception:
            return []
