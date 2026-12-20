from __future__ import annotations

import base64

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app.gateway import authorized, create_app, route_path


def test_route_ownership():
    assert route_path("/") == ("design", "/")
    assert route_path("/api/v1/designs") == ("design", "/api/v1/designs")
    assert route_path("/api/humanize") == ("writer", "/api/humanize")
    assert route_path("/writing") == ("writer", "/")
    assert route_path("/writing/settings") == ("writer", "/settings")
    assert route_path("/static/js/app.js") == ("writer", "/static/js/app.js")


def test_basic_auth_is_strict():
    token = base64.b64encode(b"studio:secret").decode()
    assert authorized(f"Basic {token}", "studio", "secret")
    assert not authorized(f"Basic {token}", "studio", "wrong")
    assert not authorized("Bearer nope", "studio", "secret")
    assert not authorized("Basic broken", "studio", "secret")


@pytest.mark.asyncio
async def test_gateway_requires_auth_and_proxies_routes():
    async def upstream(request):
        return web.json_response({"path": request.path, "query": request.query_string})

    design_server = TestServer(web.Application())
    writer_server = TestServer(web.Application())
    design_server.app.router.add_route("*", "/{tail:.*}", upstream)
    writer_server.app.router.add_route("*", "/{tail:.*}", upstream)
    await design_server.start_server()
    await writer_server.start_server()
    app = create_app("studio", "secret", str(writer_server.make_url("/")), str(design_server.make_url("/")))
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        assert (await client.get("/api/humanize")).status == 401
        token = base64.b64encode(b"studio:secret").decode()
        headers = {"Authorization": f"Basic {token}"}
        response = await client.get("/writing/settings", headers=headers)
        assert response.status == 200
        assert (await response.json())["path"] == "/settings"
        response = await client.get("/api/v1/designs?limit=2", headers=headers)
        assert response.status == 200
        body = await response.json()
        assert body["path"] == "/api/v1/designs"
        assert body["query"] == "limit=2"
    finally:
        await client.close()
        await design_server.close()
        await writer_server.close()
