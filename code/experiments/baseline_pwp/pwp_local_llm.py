"""PWP LLM backend pointing at a local OpenAI-compatible server.

PWP ships an ``OpenRouterLLM`` that speaks the OpenAI chat-completions protocol
(JSON schema in the system prompt, parsed and retried on failure). Our local
server (``hf_openai_server.py``) speaks the same protocol, so we only swap the
base URL, inject default sampling settings (temperature, top-p, thinking
switch) that PWP does not pass per call, and lift PWP's hard-coded 120 s HTTP
timeout, which batched local generation can exceed.
"""

from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

HERE = Path(__file__).resolve().parent
# official PWP checkout (fetch_pwp.sh); override with PWP_DIR
sys.path.insert(0, str(Path(os.environ.get("PWP_DIR", HERE / "third_party" / "PatientsWithPersonality"))))

import patient_simulator.misc.llm as pwp_llm  # noqa: E402
from patient_simulator.misc.llm import OpenRouterLLM  # noqa: E402

HTTP_TIMEOUT_SEC = 3600.0


def _async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
    kwargs["timeout"] = HTTP_TIMEOUT_SEC
    return httpx.AsyncClient(*args, **kwargs)


_httpx_shim = types.ModuleType("httpx_shim")
_httpx_shim.__dict__.update({k: getattr(httpx, k) for k in dir(httpx) if not k.startswith("__")})
_httpx_shim.AsyncClient = _async_client
pwp_llm.httpx = _httpx_shim  # only the module PWP's OpenRouterLLM resolves at call time


class LocalServerLLM(OpenRouterLLM):
    def __init__(
        self,
        model: str,
        base_url: str,
        default_sampling: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
        initial_delay: float = 2.0,
        use_cache: bool = True,
    ) -> None:
        super().__init__(
            model=model,
            api_key="EMPTY",
            max_retries=max_retries,
            initial_delay=initial_delay,
            use_cache=use_cache,
        )
        self.base_url = base_url.rstrip("/")
        self.default_sampling = dict(default_sampling or {})

    async def generate_response(
        self,
        prompt,
        system_instruction: Optional[str] = None,
        outlines_class=None,
        sampling_kwargs: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
    ) -> dict:
        merged = {**self.default_sampling, **(sampling_kwargs or {})}
        if outlines_class is not None:
            # A token cap sized for prose can cut a JSON object short.
            merged["max_tokens"] = max(int(merged.get("max_tokens") or 0), 2048)
            merged.pop("stop", None)
        return await super().generate_response(
            prompt=prompt,
            system_instruction=system_instruction,
            outlines_class=outlines_class,
            sampling_kwargs=merged,
            use_cache=use_cache and self.use_cache,
        )


    # Ministral sometimes adds JavaScript-style "// ..." comments inside its JSON (without this,
    # 21 HealthBench dialogues failed all 5 retries with "Expecting ',' delimiter"). Only when
    # PWP's own parser fails, strip such comments outside string literals and parse again.
    # Outputs that PWP already parses are unaffected.
    @classmethod
    def _parse_structured_response(cls, message, outlines_class):
        try:
            return super()._parse_structured_response(message, outlines_class)
        except Exception:
            # Also handle a JSON object whose outer braces are missing
            # ('"age": 35, "basis": ...'), seen once in HealthBench case extraction.
            text = cls._extract_message_text(message)
            if not text:
                raise
            cleaned = _JSON_LINE_COMMENT.sub(lambda m: m.group(1) or "", text) if "//" in text else text
            body = cls._strip_code_fences(cleaned).strip()
            if body.startswith('"') and '":' in body:
                cleaned = "{" + body.rstrip().rstrip(",") + "}"
            if cleaned == text:
                raise
            return super()._parse_structured_response({**message, "parsed": None, "content": cleaned}, outlines_class)


_JSON_LINE_COMMENT = re.compile(r'("(?:\\.|[^"\\])*")|//[^\n]*')


NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def qwen_llm(base_url: str, model: str, *, temperature: float, top_p: float, top_k: int | None,
             max_tokens: int, use_cache: bool = True) -> LocalServerLLM:
    sampling: Dict[str, Any] = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, **NO_THINK}
    if top_k is not None:
        sampling["top_k"] = top_k
    return LocalServerLLM(model=model, base_url=base_url, default_sampling=sampling, use_cache=use_cache)


def ministral_meta_llm(base_url: str, model: str) -> LocalServerLLM:
    # Same sampling as PWP's configs/experiment/models/ministral_3_14B_instruct_2512.yaml
    return LocalServerLLM(
        model=model,
        base_url=base_url,
        default_sampling={"temperature": 0.05, "max_tokens": 4096},
    )
