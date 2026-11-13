"""Test-only middleware controls; never loaded by the production Demo command."""

from starlette.middleware.base import BaseHTTPMiddleware


class NativePassThroughBaseHTTPMiddleware(BaseHTTPMiddleware):
    """Measure the base middleware task/stream path without request validation.

    This deliberately does not read a body, parse JSON, check a capability or
    transform any bytes. It isolates adding the BaseHTTPMiddleware call_next
    path to an otherwise native service; it is not the full MixedRequestGuard.
    """

    async def dispatch(self, request, call_next):
        return await call_next(request)
