"""Structured errors: every error response — validation failures, our own
domain errors, or an unexpected crash — comes back as the same
{"error": {"code": ..., "message": ...}} shape (schemas.ErrorResponse),
instead of each failure mode inventing its own JSON. This is what the spec
means by "structured errors" and "safe error messages": a client (or
Postman test) can always read response.json()["error"]["message"], and an
unexpected server error never leaks a stack trace or internal detail to
the caller.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("emotune")


class AppError(Exception):
    """Raise this for any expected, named failure in our own code (not FastAPI's
    own request validation, which is handled separately below)."""

    def __init__(self, code: str, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _error_body(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=_error_body(exc.code, exc.message))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 body is a verbose list of per-field errors.
        # Collapse it into our one consistent shape, keeping the useful
        # detail (which field, what was wrong) in the message.
        first = exc.errors()[0] if exc.errors() else None
        if first:
            field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
            message = f"Invalid request: {field}: {first.get('msg', 'invalid value')}"
        else:
            message = "Invalid request."
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=_error_body("validation_error", message))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_body("internal_error", "Something went wrong on our end. Please try again."),
        )
