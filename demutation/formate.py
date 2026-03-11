# coding: utf-8
"""
Code formatting helpers for demutation.

Supported methods:
- direct: use formatter tools to normalize code style/indentation directly.
- llm: send prompt directly to configured chat-completions API.
"""
from __future__ import annotations

import ast
import json
import re
import urllib.error
import urllib.request

# Import centralized configuration
import sys
from pathlib import Path

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import get_settings

# Get LLM configuration from centralized settings
_settings = get_settings()
API_KEY = _settings.get_llm_api_key()
API_URL = _settings.get_llm_api_url()
DEFAULT_MODEL = _settings.get_llm_model()
DEFAULT_TIMEOUT = _settings.get_llm_timeout()

def build_llm_format_prompt(code: str) -> str:
    return (
        "You are an expert Python code normalizer.\n"
        "Rewrite the code while preserving semantics exactly.\n\n"
        "Hard constraints:\n"
        "1) Keep the program behavior unchanged.\n"
        "2) Use clear, common, meaningful variable/function names.\n"
        "3) Apply clean and consistent Python formatting (PEP 8 style).\n"
        "4) Keep imports, control flow, and return values semantically identical.\n"
        "5) Do not add explanations, comments, markdown, or extra text.\n"
        "6) Return only final Python code.\n\n"
        "Input code:\n"
        "```python\n"
        f"{code}\n"
        "```"
    )


def _extract_code_block(text: str) -> str:
    fence_match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text.strip()


def _call_llm_api(prompt: str, model: str = DEFAULT_MODEL, timeout: int = DEFAULT_TIMEOUT) -> str:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a strict Python code rewriter. Output code only.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.2,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"LLM API HTTP error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM API connection error: {exc}") from exc

    try:
        obj = json.loads(raw)
        content = obj["choices"][0]["message"]["content"]
    except Exception as exc:
        raise RuntimeError(f"Invalid LLM API response: {raw[:500]}") from exc

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM API returned empty content.")
    return content


def format_code_direct(code: str) -> str:
    """
    Format code directly with local tools.
    Falls back progressively: yapf -> black -> autopep8 -> ast.unparse.
    """
    stripped = code.strip()
    if not stripped:
        return code

    # yapf
    try:
        from yapf.yapflib.yapf_api import FormatCode  # type: ignore

        formatted, _ = FormatCode(code, style_config="pep8")
        return formatted
    except Exception:
        pass

    # black
    try:
        import black  # type: ignore

        return black.format_str(code, mode=black.FileMode())
    except Exception:
        pass

    # autopep8
    try:
        import autopep8  # type: ignore

        return autopep8.fix_code(code)
    except Exception:
        pass

    # ast fallback
    try:
        return ast.unparse(ast.parse(code))
    except Exception:
        return code


def format_code_llm(code: str) -> str:
    """
    Format code via configured LLM API endpoint.
    """
    prompt = build_llm_format_prompt(code)
    response = _call_llm_api(prompt)
    if not isinstance(response, str) or not response.strip():
        raise ValueError("LLM API returned empty or non-string response.")

    return _extract_code_block(response)


def format_code(
    code: str,
    method: str = "direct",
) -> str:
    method = method.lower().strip()
    if method == "direct":
        return format_code_direct(code)
    if method == "llm":
        return format_code_llm(code)
    raise ValueError(f"Unsupported formate method: {method}")

