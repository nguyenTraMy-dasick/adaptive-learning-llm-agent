"""Client gọi LLM cho LLMPolicy, không phụ thuộc thư viện ngoài (chỉ dùng urllib).

`OpenAICompatibleClient` gọi endpoint `POST {base_url}/chat/completions` theo định dạng
OpenAI Chat Completions. Nhiều nhà cung cấp và server local hỗ trợ định dạng này;
đổi nhà cung cấp chỉ cần đổi biến môi trường, không sửa code policy.

Biến môi trường (xem .env.example):
    LLM_BASE_URL     ví dụ https://api.openai.com/v1 hoặc http://localhost:11434/v1
    LLM_API_KEY      khóa API (có thể để trống với server local)
    LLM_MODEL        tên model
    LLM_TEMPERATURE  mặc định 0 để kết quả ổn định nhất có thể
    LLM_REQUESTS_PER_MINUTE  (tùy chọn) giãn cách request theo giới hạn của tài khoản, ví dụ 10
    LLM_REASONING_EFFORT     (tùy chọn) gửi kèm reasoning_effort, ví dụ low
    LLM_SYSTEM_AS_USER       (tùy chọn) 1 = gộp system prompt vào tin nhắn user
    LLM_TIMEOUT              (tùy chọn) số giây chờ mỗi request, mặc định 60
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Sequence


class LLMClientError(RuntimeError):
    """Lỗi gọi API (mạng, quota, xác thực...). Không phải lỗi quyết định của LLM."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False,
                 retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


def load_env_file(path: str | os.PathLike[str] = ".env", override: bool = False) -> dict[str, str]:
    """Đọc file .env đơn giản (KEY=VALUE, bỏ dòng trống và #) vào os.environ.

    Không ghi đè biến đã có trừ khi override=True. Trả về các biến đã đọc.
    """
    loaded: dict[str, str] = {}
    if not os.path.exists(path):
        return loaded
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            loaded[key] = value
            if override or key not in os.environ:
                os.environ[key] = value
    return loaded


RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAICompatibleClient:
    """Gọi POST {base_url}/chat/completions, chịu được giới hạn tần suất của free tier.

    - `requests_per_minute`: giãn cách các request (ví dụ 10 → cách nhau ít nhất 6 giây).
    - Lỗi tạm thời (HTTP 408/429/5xx, mất mạng, timeout) được thử lại tối đa `max_attempts`
      lần với thời gian chờ tăng dần (hoặc theo Retry-After / retryDelay của server).
      Hết số lần thử thì raise LLMClientError: người gọi nên DỪNG chạy, không tính là
      quyết định sai của LLM.
    - `system_as_user`: gộp system prompt vào tin nhắn user đầu tiên, cho model không hỗ trợ
      vai trò system.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        extra_body: Mapping[str, Any] | None = None,
        requests_per_minute: float | None = None,
        max_attempts: int = 6,
        max_backoff: float = 120.0,
        reasoning_effort: str | None = None,
        system_as_user: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})
        if reasoning_effort:
            self.extra_body.setdefault("reasoning_effort", reasoning_effort)
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self.max_attempts = max_attempts
        self.max_backoff = max_backoff
        self.system_as_user = system_as_user
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self.calls = 0  # số request đã gửi (kể cả thử lại), để theo dõi quota

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> OpenAICompatibleClient:
        env = os.environ if environ is None else environ
        missing = [k for k in ("LLM_BASE_URL", "LLM_MODEL") if not env.get(k)]
        if missing:
            raise LLMClientError(f"Missing environment variables: {', '.join(missing)}")
        rpm = env.get("LLM_REQUESTS_PER_MINUTE", "").strip()
        return cls(
            base_url=env["LLM_BASE_URL"],
            model=env["LLM_MODEL"],
            api_key=env.get("LLM_API_KEY") or None,
            temperature=float(env.get("LLM_TEMPERATURE", "0") or 0),
            timeout=float(env.get("LLM_TIMEOUT", "60") or 60),
            requests_per_minute=float(rpm) if rpm else None,
            reasoning_effort=(env.get("LLM_REASONING_EFFORT") or "").strip() or None,
            system_as_user=(env.get("LLM_SYSTEM_AS_USER", "").strip().lower() in {"1", "true", "yes"}),
        )

    def _prepare_messages(self, messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        if not self.system_as_user:
            return msgs
        system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        rest = [m for m in msgs if m["role"] != "system"]
        if system and rest and rest[0]["role"] == "user":
            rest[0] = {"role": "user", "content": f"{system}\n\n{rest[0]['content']}"}
        elif system:
            rest.insert(0, {"role": "user", "content": system})
        return rest

    def build_request(self, messages: Sequence[Mapping[str, str]]) -> urllib.request.Request:
        body = {
            "model": self.model,
            "messages": self._prepare_messages(messages),
            "temperature": self.temperature,
            **self.extra_body,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _send(self, request: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            retry_after = _retry_after(exc.headers.get("Retry-After") if exc.headers else None, detail)
            raise LLMClientError(f"HTTP {exc.code}: {detail[:500]}", status=exc.code,
                                 retryable=exc.code in RETRYABLE_STATUS, retry_after=retry_after) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"Cannot reach {self.base_url}: {exc.reason}", retryable=True) from exc
        except (TimeoutError, ConnectionError) as exc:
            raise LLMClientError(f"Network error: {type(exc).__name__}: {exc}", retryable=True) from exc
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"Response is not JSON: {exc.msg}", retryable=True) from exc

    def _pace(self) -> None:
        if self.min_interval and self._last_request is not None:
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def __call__(self, messages: Sequence[Mapping[str, str]]) -> str:
        last_error: LLMClientError | None = None
        for attempt in range(self.max_attempts):
            request = self.build_request(messages)
            self._pace()
            self.calls += 1
            try:
                data = self._send(request)
                break
            except LLMClientError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.max_attempts - 1:
                    raise
                delay = exc.retry_after if exc.retry_after is not None else 2.0 * (2 ** attempt)
                self._sleep(min(self.max_backoff, delay))
        else:  # pragma: no cover - vòng lặp luôn break hoặc raise
            raise last_error or LLMClientError("no response")
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected response format: {str(data)[:300]}") from exc
        if not isinstance(content, str):
            raise LLMClientError("Response content is not text")
        return content


def _retry_after(header: str | None, body: str) -> float | None:
    """Đọc thời gian chờ server gợi ý: header Retry-After hoặc trường retryDelay (Gemini)."""
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body or "")
    return float(match.group(1)) if match else None
