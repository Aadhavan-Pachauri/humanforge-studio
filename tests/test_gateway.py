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


@pytest.mark.asyncio
async def test_public_gateway_needs_no_username_password_or_key(monkeypatch):
    monkeypatch.delenv("HUMANFORGE_SHARED_DESIGN_PASSWORD", raising=False)
    writer = web.Application()
    writer.router.add_get('/api/health', lambda request: web.json_response({"ok": True}))
    upstream = TestServer(writer)
    await upstream.start_server()
    client = TestClient(TestServer(create_app('', '', str(upstream.make_url('/')), str(upstream.make_url('/')))))
    await client.start_server()
    try:
        response = await client.get('/api/health')
        assert response.status == 200
        assert (await response.json())["ok"] is True
        assert "WWW-Authenticate" not in response.headers
        health = await client.get('/__workspace_health')
        assert (await health.json())["access"] == "public"
    finally:
        await client.close()
        await upstream.close()


@pytest.mark.asyncio
async def test_shared_design_session_is_internal(monkeypatch):
    monkeypatch.setenv('HUMANFORGE_SHARED_DESIGN_PASSWORD', 'internal-not-a-viewer-password')
    async def login(request):
        payload = await request.json()
        assert payload['password'] == 'internal-not-a-viewer-password'
        response = web.json_response({"ok": True})
        response.set_cookie('session', 'private-test-session')
        return response
    async def me(request):
        assert request.cookies.get('session') == 'private-test-session'
        return web.json_response({"name": "Shared workspace"})
    design = web.Application()
    design.router.add_post('/api/v1/auth/login', login)
    design.router.add_get('/api/v1/me', me)
    server = TestServer(design)
    await server.start_server()
    client = TestClient(TestServer(create_app('', '', str(server.make_url('/')), str(server.make_url('/')))))
    await client.start_server()
    try:
        response = await client.get('/api/v1/me')
        assert response.status == 200
        assert not response.cookies  # no API token is requested from the visitor
        redirect = await client.get('/login', allow_redirects=False)
        assert redirect.status == 302 and redirect.headers['Location'] == '/dashboard'
    finally:
        await client.close()
        await server.close()
