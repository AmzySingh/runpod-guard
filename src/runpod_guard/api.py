from __future__ import annotations

import json
import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable


API_BASE_URL = "https://api.runpod.io/v2"
# A stopped (non-billable compute) Pod. v2 reports the actual state in `status`.
STOPPED_STATUSES = frozenset({"EXITED"})
# A Pod whose start has been accepted and is booting or running.
STARTED_STATUSES = frozenset({"PROVISIONING", "STARTING", "RUNNING"})
# Never follow more cursors than this; a provider loop must fail closed.
MAX_LIST_PAGES = 100


# Runpod's documented 404 details for a missing Pod (v2 spec and migration guide),
# compared after whitespace/case normalisation and without a trailing period.
POD_NOT_FOUND_DETAILS = frozenset({"pod not found", "the requested pod does not exist"})


class RunpodAPIError(RuntimeError):
    """A Runpod REST request failed."""

    def __init__(self, message: str, status_code: int | None = None,
                 detail: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail

    @property
    def retryable(self) -> bool:
        return (self.status_code is None or self.status_code in {408, 429} or
                500 <= self.status_code < 600)


class RunpodPodNotFound(RunpodAPIError):
    """An authoritative Pod lookup reported that the Pod does not exist."""


def pod_status(pod: Any) -> str | None:
    """Return a v2 Pod's actual lifecycle state, or None when it is not reported."""
    if not isinstance(pod, dict):
        return None
    status = pod.get("status")
    return status if isinstance(status, str) else None


class RunpodAPI:
    def __init__(self, api_key: str, base_url: str = API_BASE_URL,
                 opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        if not api_key.strip():
            raise ValueError("Runpod API key is empty")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._opener = opener

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.api_key.encode()).hexdigest()[:16]

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        request = urllib.request.Request(
            f"{self.base_url}{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                # Cloudflare rejects urllib's default signature with error 1010.
                "User-Agent": "runpod-guard/0.1",
            },
        )
        try:
            with self._opener(request, timeout=60) as response:
                raw = response.read().decode()
        except urllib.error.HTTPError as error:
            raw_detail = error.read().decode(errors="replace")[:800].replace(
                self.api_key, "[REDACTED]")
            detail = None
            try:
                problem = json.loads(raw_detail)
                if isinstance(problem, dict) and isinstance(problem.get("detail"), str):
                    detail = problem["detail"]
            except ValueError:
                pass
            raise RunpodAPIError(
                f"Runpod {method} {path} returned {error.code}: {raw_detail}", error.code,
                detail,
            ) from None
        except urllib.error.URLError as error:
            raise RunpodAPIError(f"Runpod {method} {path} failed: {error.reason}") from error
        except TimeoutError as error:
            raise RunpodAPIError(f"Runpod {method} {path} timed out") from error
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            raise RunpodAPIError(f"Runpod {method} {path} returned invalid JSON") from None

    def list_pods(self) -> list[dict[str, Any]]:
        """Return every Pod on every page, or raise. A partial list is never returned.

        Callers prove deletion by absence from this list, so any page that cannot be
        read or understood must fail closed rather than look like "no more Pods".
        """
        pods: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _page in range(MAX_LIST_PAGES):
            path = "/pods" if cursor is None else \
                f"/pods?{urllib.parse.urlencode({'cursor': cursor})}"
            response = self.request("GET", path)
            if (not isinstance(response, dict) or not isinstance(response.get("pods"), list)
                    or not isinstance(response.get("pagination"), dict)):
                raise RunpodAPIError("Runpod GET /pods returned an unexpected response shape")
            page = response["pods"]
            if any(not isinstance(pod, dict) or not isinstance(pod.get("id"), str) or
                   not pod["id"] for pod in page):
                raise RunpodAPIError("Runpod GET /pods returned a Pod without a valid ID")
            pods.extend(page)
            pagination = response["pagination"]
            has_next = pagination.get("hasNextPage")
            next_cursor = pagination.get("nextCursor")
            if has_next is False:
                # A terminal page must not also advertise a cursor; contradictory
                # metadata could hide Pods, so it is not proof of a complete list.
                if next_cursor is not None:
                    raise RunpodAPIError("Runpod GET /pods returned ambiguous pagination")
                return pods
            if has_next is not True or not isinstance(next_cursor, str) or not next_cursor:
                raise RunpodAPIError("Runpod GET /pods returned ambiguous pagination")
            if next_cursor in seen_cursors:
                raise RunpodAPIError("Runpod GET /pods repeated a pagination cursor")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise RunpodAPIError(f"Runpod GET /pods exceeded {MAX_LIST_PAGES} pages")

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        quoted = urllib.parse.quote(pod_id, safe="")
        try:
            pod = self.request("GET", f"/pods/{quoted}")
        except RunpodAPIError as error:
            if error.status_code == 404 and self._is_pod_not_found(error.detail):
                # Keep this typed signal narrower than generic endpoint 404s, such as
                # an unknown route. An ordered reuse caller may safely retire only a
                # failed lookup that names the missing Pod.
                raise RunpodPodNotFound("Runpod Pod was not found", 404, error.detail) from None
            raise
        if not isinstance(pod, dict) or pod.get("id") != pod_id:
            raise RunpodAPIError("Runpod GET /pods/{id} returned an unexpected response shape")
        return pod

    @staticmethod
    def _is_pod_not_found(detail: str | None) -> bool:
        if not detail:
            return False
        # Exact known wordings only: a substring match would also accept route or
        # upstream failures that merely mention a Pod path, and retire a live lease.
        text = " ".join(detail.split()).casefold().rstrip(".")
        return text in POD_NOT_FOUND_DETAILS

    def create_pod(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/pods", body)

    def gpu_availability(self, cloud: str) -> dict[str, str]:
        """Map GPU type IDs to current Pod stock (HIGH, MEDIUM, LOW, NONE)."""
        query = urllib.parse.urlencode(
            {"include": "AVAILABILITY", "product": "POD", "cloud": cloud})
        response = self.request("GET", f"/catalog/gpus?{query}")
        if not isinstance(response, dict) or not isinstance(response.get("gpus"), list):
            raise RunpodAPIError("Runpod GET /catalog/gpus returned an unexpected response shape")
        return {gpu["id"]: gpu["availability"] for gpu in response["gpus"]
                if isinstance(gpu, dict) and isinstance(gpu.get("id"), str) and
                isinstance(gpu.get("availability"), str)}

    def pod_action(self, pod_id: str, action: str) -> Any:
        if action not in {"start", "stop"}:
            raise ValueError(f"unsupported Pod action {action!r}")
        quoted = urllib.parse.quote(pod_id, safe="")
        return self.request("POST", f"/pods/{quoted}/action", {"action": action})

    def start_pod(self, pod_id: str) -> None:
        self.pod_action(pod_id, "start")

    def stop_pod(self, pod_id: str) -> None:
        self.pod_action(pod_id, "stop")

    def stop_and_confirm(self, pod_id: str, attempts: int = 8,
                         sleeper: Callable[[float], None] = time.sleep) -> bool:
        """Stop repeatedly and confirm a non-billable compute state."""
        stopped_reads = 0
        for attempt in range(attempts):
            try:
                # v2 answers 409 for `stop` on an already-stopped Pod; the status
                # reads below, not this response, decide the outcome.
                self.stop_pod(pod_id)
            except (RunpodAPIError, TimeoutError, OSError):
                pass
            sleeper(min(2 + attempt * 2, 10))
            try:
                if pod_status(self.get_pod(pod_id)) in STOPPED_STATUSES:
                    stopped_reads += 1
                    if stopped_reads >= 2:
                        return True
                else:
                    stopped_reads = 0
            except (RunpodAPIError, TimeoutError, OSError):
                stopped_reads = 0
        return False

    def delete_pod(self, pod_id: str) -> None:
        quoted = urllib.parse.quote(pod_id, safe="")
        self.request("DELETE", f"/pods/{quoted}")

    def delete_and_confirm(self, pod_id: str, attempts: int = 8,
                           sleeper: Callable[[float], None] = time.sleep) -> bool:
        """Delete repeatedly and confirm absence; never trust DELETE alone."""
        absent_reads = 0
        for attempt in range(attempts):
            try:
                self.delete_pod(pod_id)
            except (RunpodAPIError, TimeoutError, OSError):
                pass
            sleeper(min(2 + attempt * 2, 10))
            try:
                # list_pods walks every page or raises; a partial list never counts.
                if pod_id not in {pod.get("id") for pod in self.list_pods()}:
                    absent_reads += 1
                    if absent_reads >= 2:
                        return True
                else:
                    absent_reads = 0
            except (RunpodAPIError, TimeoutError, OSError):
                absent_reads = 0
        return False
