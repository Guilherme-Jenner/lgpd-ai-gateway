import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
import psycopg

from app.api.dependencies import Storage, build_pii_protector, get_storage
from app.api.routes import router
from app.infrastructure.config import load_settings
from app.infrastructure.providers.http_pool import close_http_pools

_logger = logging.getLogger("lgpd_gateway.main")
_PURGE_INTERVAL_SECONDS = 3600


async def _purge_forever(storage: Storage) -> None:
    while True:
        try:
            await asyncio.to_thread(storage.purge_expired)
        except Exception as exc:
            _logger.warning("purge_failed err=%s", type(exc).__name__)
        await asyncio.sleep(_PURGE_INTERVAL_SECONDS)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    storage = get_storage()
    purge = asyncio.create_task(_purge_forever(storage))
    yield
    purge.cancel()
    await close_http_pools()
    if storage.db is not None:
        storage.db.close()


def create_app() -> FastAPI:
    """Application factory for the LGPD AI Gateway with security response headers."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    build_pii_protector(load_settings())  # fail at startup, not on the first request
    application = FastAPI(title="LGPD AI Gateway", lifespan=_lifespan)

    @application.exception_handler(psycopg.Error)
    async def database_unavailable(_request: Request, exc: psycopg.Error) -> JSONResponse:
        _logger.error("database_error err=%s", type(exc).__name__)
        return JSONResponse({"detail": "Storage unavailable"}, status_code=503)

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/xray"):
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'",
            )
        return response

    application.include_router(router)
    return application


app = create_app()
