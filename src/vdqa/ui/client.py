"""The UI's client for the public /v1 routes. The UI uses only these HTTP calls, like any other client."""
import httpx


class ApiError(Exception):
    def __init__(self, status: int, message: str, retry_after: str | None = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status, self.message, self.retry_after = status, message, retry_after


def _detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail")
    except Exception:
        return r.text[:200] or r.reason_phrase
    if isinstance(d, list):  # FastAPI validation errors
        return "; ".join(str(e.get("msg", e)) for e in d)
    return str(d)


class ApiClient:
    def __init__(self, base_url: str, key: str, http: httpx.Client | None = None, timeout_s: float = 60):
        self.http = http or httpx.Client(base_url=base_url, timeout=timeout_s)
        self.headers = {"X-API-Key": key}

    def _call(self, method: str, path: str, **kw) -> httpx.Response:
        r = self.http.request(method, path, headers=self.headers, **kw)
        if r.status_code >= 400:
            raise ApiError(r.status_code, _detail(r), r.headers.get("Retry-After"))
        return r

    def collections(self) -> list[dict]:
        return self._call("GET", "/v1/collections").json()

    def collection(self, cid: str) -> dict:
        return self._call("GET", f"/v1/collections/{cid}").json()

    def ask(self, cid: str, question: str) -> str:
        return self._call("POST", "/v1/questions", json={"collection_id": cid, "question": question}).json()["job_id"]

    def upload(self, filename: str, data: bytes, name: str) -> tuple[str, str]:
        r = self._call("POST", "/v1/collections", files={"file": (filename, data, "application/pdf")},
                       data={"name": name}).json()
        return r["collection_id"], r["job_id"]

    def job(self, jid: str) -> dict:
        return self._call("GET", f"/v1/jobs/{jid}").json()

    def page_png(self, page_id: str, highlight: str = "") -> bytes:
        params = {"highlight": highlight} if highlight else None
        return self._call("GET", f"/v1/pages/{page_id}/image", params=params).content
