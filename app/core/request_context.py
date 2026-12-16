"""Request IDs: generated or accepted per request, echoed in X-Request-ID and in
every client-facing error, and attached to server-side logs. Clients get the ID;
details stay in the logs."""
import hashlib
import hmac
import json
import re
import time
import uuid
from contextvars import ContextVar
from typing import Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "x-request-id"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_request_id: ContextVar[str] = ContextVar("request_id", default="")
request_id_var = _request_id
_log_user: ContextVar[Optional[str]] = ContextVar("log_user", default=None)

GENERIC_ERROR_MESSAGE = (
    "Something went wrong on our side. Please try again; if it keeps happening, "
    "contact support with the request ID."
)


def set_log_user(user_id: Optional[str]) -> None:
    """Attach the current user to this request's logs as a keyed hash (never the raw id)."""
    if not user_id:
        _log_user.set(None)
        return
    from app.core.config import settings

    digest = hmac.new(settings.JWT_SECRET_KEY.encode(), user_id.encode(), hashlib.sha256).hexdigest()
    _log_user.set(digest[:16])


def current_log_user() -> Optional[str]:
    return _log_user.get()


def get_request_id() -> str:
    return _request_id.get() or "unknown"


def public_error_detail(message: str = GENERIC_ERROR_MESSAGE) -> str:
    """A string `detail` for HTTPException that keeps the API shape and carries the ID."""
    return f"{message} (request ID: {get_request_id()})"


def public_error(message: str = GENERIC_ERROR_MESSAGE) -> dict:
    """The only shape of error detail that may be sent to a client."""
    return {"detail": message, "request_id": get_request_id()}


class RequestIdMiddleware:
    """Pure ASGI middleware (safe for streaming responses)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = ""
        for name, value in scope.get("headers", []):
            if name == REQUEST_ID_HEADER.encode():
                incoming = value.decode("latin-1")
                break
        rid = incoming if _SAFE_ID.match(incoming) else uuid.uuid4().hex
        token = _request_id.set(rid)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != REQUEST_ID_HEADER.encode()]
                headers.append((REQUEST_ID_HEADER.encode(), rid.encode()))
                message["headers"] = headers
            await send(message)

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send_with_id(message)

        from app.core import telemetry

        status_code = 500
        started_at = time.perf_counter()

        async def observing_send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await tracking_send(message)

        http_span = telemetry.span(f"HTTP {scope.get('method')}", http__method=scope.get("method"),
                                   http__target=scope.get("path"), request_id=rid)
        sp = http_span.__enter__()
        try:
            await self.app(scope, receive, observing_send)
        except Exception as exc:
            # Starlette's own 500 handler sits outside this middleware; answer here so the
            # response keeps the request ID and never carries exception details.
            from app.core.logging import logger

            logger.error(
                f"Unhandled exception request_id={rid} {scope.get('method')} {scope.get('path')}: {exc!r}",
                exc_info=True,
            )
            if started:
                raise
            body = json.dumps(public_error()).encode()
            await send_with_id({
                "type": "http.response.start",
                "status": 500,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            })
            await send_with_id({"type": "http.response.body", "body": body})
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            sp.set_attribute("http.route", route)
            sp.set_attribute("http.status_code", status_code)
            http_span.__exit__(None, None, None)
            telemetry.HTTP_LATENCY.labels(method=scope.get("method", ""), route=route,
                                          status=str(status_code)).observe(time.perf_counter() - started_at)
            _log_user.set(None)
            _request_id.reset(token)
