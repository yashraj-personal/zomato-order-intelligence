"""Small secret-safe HTTP helper shared by optional cloud providers."""

from __future__ import annotations

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def post_json(url: str, payload: dict, headers: dict[str, str], timeout: float = 18.0) -> tuple[dict | None, str | None]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error = "provider_unavailable"
    for attempt in range(2):
        request = Request(url, data=body, headers={**headers, "Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=timeout) as response:
                parsed = json.loads(response.read().decode("utf-8"))
                return (parsed if isinstance(parsed, dict) else None), None
        except HTTPError as exc:
            last_error = f"http_{exc.code}"
            if attempt == 0 and (exc.code == 429 or 500 <= exc.code <= 599):
                time.sleep(0.25)
                continue
            return None, last_error
        except (URLError, TimeoutError, OSError, ValueError):
            return None, last_error
    return None, last_error
