import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

import httpx

_POOLS: dict[tuple[int, float], httpx.AsyncClient] = {}


@asynccontextmanager
async def borrow_http_client(
    timeout: float, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield a pooled AsyncClient per running event loop, or an isolated one for custom transports."""
    if transport is not None:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            yield client
        return

    loop = asyncio.get_running_loop()
    key = (id(loop), timeout)
    client = _POOLS.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        _POOLS[key] = client
    yield client


async def close_http_pools() -> None:
    """Close all pooled HTTP clients on application shutdown."""
    clients = list(_POOLS.values())
    _POOLS.clear()
    for client in clients:
        if not client.is_closed:
            await client.aclose()
