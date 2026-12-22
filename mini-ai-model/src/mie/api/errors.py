"""Map MIE exceptions onto JSON HTTP errors without leaking internals."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from mie.core.exceptions import MieError

_HTTP_CODES = {
    400: "bad_request",
    401: "authentication_required",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    421: "misdirected_request",
    422: "unprocessable_entity",
    429: "rate_limited",
    504: "request_timeout",
}

logger = logging.getLogger("mie.api.errors")


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def error_content(code: str, message: str, details: dict, request: Request | None = None) -> dict:
    error: dict = {"code": code, "message": message, "details": details}
    if request is not None:
        request_id = _request_id(request)
        if request_id:
            error["request_id"] = request_id
    return {"error": error}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(MieError)
    async def handle_mie_error(request: Request, exc: MieError) -> JSONResponse:
        log = logger.warning if exc.http_status < 500 else logger.error
        log(
            "%s %s failed: %s (%s) [request_id=%s]",
            request.method,
            request.url.path,
            exc.message,
            exc.code,
            _request_id(request),
        )
        return JSONResponse(
            status_code=exc.http_status,
            content=error_content(exc.code, exc.message, dict(exc.details), request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "http_error")
        message = exc.detail if isinstance(exc.detail, str) else "Request failed"
        logger.warning(
            "%s %s rejected: %s (%s) [request_id=%s]",
            request.method,
            request.url.path,
            message,
            code,
            _request_id(request),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_content(code, message, {}, request),
            headers=dict(exc.headers or {}),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        problems = [
            {
                "location": ".".join(str(part) for part in error.get("loc", ())),
                "message": error.get("msg", "invalid value"),
                "type": error.get("type", "value_error"),
            }
            for error in exc.errors()
        ]
        first = problems[0] if problems else {"location": "body", "message": "invalid request"}
        logger.warning(
            "%s %s validation failed: %s [request_id=%s]",
            request.method,
            request.url.path,
            first["message"],
            _request_id(request),
        )
        return JSONResponse(
            status_code=422,
            content=error_content(
                "validation_error",
                f"Invalid request: {first['location']}: {first['message']}",
                {"errors": problems},
                request,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "%s %s raised an unhandled error [request_id=%s]",
            request.method,
            request.url.path,
            _request_id(request),
        )
        return JSONResponse(
            status_code=500,
            content=error_content("internal_error", "Internal server error", {}, request),
        )
