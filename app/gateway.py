"""Single-origin Kaggle gateway for HyCanvas and HumanForge.

The gateway is intended to bind to 127.0.0.1 behind cloudflared. A password
is mandatory because a Cloudflare quick tunnel is otherwise publicly reachable.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import os

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from yarl import URL

_HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
                "te", "trailer", "transfer-encoding", "upgrade", "content-length"}


def route_path(path: str) -> tuple[str, str]:
    """HyCanvas owns / and /api/v1; the writing app owns /writing and /api."""
    if path == "/writing" or path.startswith("/writing/"):
        return "writer", path[len("/writing"):] or "/"
    if path == "/static" or path.startswith("/static/"):
        return "writer", path
    if path.startswith("/api/v1/") or path == "/api/v1" or path.startswith("/api/docs"):
        return "design", path
    if path == "/api" or path.startswith("/api/"):
        return "writer", path
    return "design", path


def authorized(header: str, username: str, password: str) -> bool:
    try:
        scheme, value = header.split(" ", 1)
        if scheme.lower() != "basic":
            return False
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
        user, supplied = decoded.split(":", 1)
        return hmac.compare_digest(user, username) and hmac.compare_digest(supplied, password)
    except (ValueError, UnicodeError, binascii.Error):
        return False


@web.middleware
async def access_control(request: web.Request, handler):
    if not authorized(request.headers.get("Authorization", ""), request.app["username"], request.app["password"]):
        return web.Response(status=401, text="Authentication required", headers={"WWW-Authenticate": 'Basic realm="Writing workspace", charset="UTF-8"'})
    return await handler(request)


async def _proxy(request: web.Request) -> web.StreamResponse:
    service, path = route_path(request.rel_url.raw_path)
    origin = request.app[service]
    query = f"?{request.rel_url.raw_query_string}" if request.rel_url.raw_query_string else ""
    url = URL(origin + path + query, encoded=True)
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS | {"host", "authorization"}}
    # Preserve the public host for upstream absolute links and cookie handling.
    headers["Host"] = request.host
    headers["X-Forwarded-Host"] = request.host
    headers["X-Forwarded-Proto"] = request.headers.get("X-Forwarded-Proto", request.scheme)
    session: ClientSession = request.app["session"]
    if request.headers.get("Upgrade", "").lower() == "websocket":
        # Connect upstream before accepting the client's websocket so an error
        # can be returned as an ordinary HTTP response.
        headers.pop("Sec-WebSocket-Key", None)
        headers.pop("Sec-WebSocket-Version", None)
        headers.pop("Sec-WebSocket-Extensions", None)
        headers.pop("Sec-WebSocket-Protocol", None)
        protocols = [p.strip() for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
        async with session.ws_connect(url, headers=headers, protocols=protocols) as upstream:
            downstream = web.WebSocketResponse(protocols=protocols)
            await downstream.prepare(request)

            async def forward(source, target):
                async for msg in source:
                    if msg.type == WSMsgType.TEXT:
                        await target.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await target.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break
                await target.close()

            await asyncio.gather(forward(upstream, downstream), forward(downstream, upstream))
            return downstream
    async with session.request(request.method, url, headers=headers, data=request.content, allow_redirects=False) as upstream:
        response_headers = []
        for key, value in upstream.headers.items():
            if key.lower() in _HOP_HEADERS:
                continue
            if key.lower() == "location" and service == "writer" and value.startswith("/") and not value.startswith("/writing"):
                value = "/writing" + value
            response_headers.append((key, value))
        response = web.StreamResponse(status=upstream.status, headers=response_headers)
        await response.prepare(request)
        async for chunk in upstream.content.iter_chunked(65536):
            await response.write(chunk)
        await response.write_eof()
        return response


async def proxy(request: web.Request) -> web.StreamResponse:
    try:
        return await _proxy(request)
    except (ClientError, asyncio.TimeoutError, ConnectionError) as exc:
        return web.Response(status=502, text=f"Upstream service unavailable: {type(exc).__name__}")


async def lifespan(app: web.Application):
    timeout = ClientTimeout(total=3600, connect=15, sock_connect=15)
    async with ClientSession(auto_decompress=False, timeout=timeout) as session:
        app["session"] = session
        yield


def create_app(username: str, password: str, writer: str, design: str) -> web.Application:
    if not username or not password:
        raise ValueError("HUMANFORGE_GATEWAY_USER and HUMANFORGE_GATEWAY_PASSWORD must be set")
    app = web.Application(middlewares=[access_control], client_max_size=128 * 1024 * 1024)
    app.update(username=username, password=password, writer=writer.rstrip("/"), design=design.rstrip("/"))
    app.cleanup_ctx.append(lifespan)
    app.router.add_route("*", "/{path:.*}", proxy)
    return app


if __name__ == "__main__":
    web.run_app(
        create_app(os.getenv("HUMANFORGE_GATEWAY_USER", ""), os.getenv("HUMANFORGE_GATEWAY_PASSWORD", ""),
                   os.getenv("HUMANFORGE_WRITER_ORIGIN", "http://127.0.0.1:8787"),
                   os.getenv("HUMANFORGE_DESIGN_ORIGIN", "http://127.0.0.1:8005")),
        host="127.0.0.1", port=int(os.getenv("HUMANFORGE_GATEWAY_PORT", "8790")),
    )
