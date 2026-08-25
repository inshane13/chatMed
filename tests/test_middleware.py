"""Fetch-Metadata SameSite guard: raw-ASGI behaviour tests."""

import asyncio
import json

import pytest

from middleware import SameSiteGuardMiddleware


def make_scope(site=None, mode=None, method="GET", path="/"):
    headers = []
    if site is not None:
        headers.append((b"sec-fetch-site", site.encode()))
    if mode is not None:
        headers.append((b"sec-fetch-mode", mode.encode()))
    return {"type": "http", "method": method, "path": path, "headers": headers}


class Recorder:
    """ASGI app double that also captures what the middleware sends."""

    def __init__(self):
        self.passed = False
        self.status = None
        self.body = b""

    async def __call__(self, scope, receive, send):
        self.passed = True

    async def capture_send(self, message):
        if message["type"] == "http.response.start":
            self.status = message["status"]
        elif message["type"] == "http.response.body":
            self.body += message.get("body", b"")


def drive_sync(scope):
    rec = Recorder()
    mw = SameSiteGuardMiddleware(rec)

    async def run():
        await mw(scope, None, rec.capture_send)

    asyncio.run(run())
    return rec


def test_no_headers_pass_through():
    assert drive_sync(make_scope()).passed


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_allowed_sites_pass(site):
    assert drive_sync(make_scope(site=site)).passed


def test_case_insensitive_header_values():
    assert drive_sync(make_scope(site="Same-Origin")).passed


def test_cross_site_navigation_get_allowed():
    # OAuth providers redirect back as top-level cross-site GET navigations.
    scope = make_scope(site="cross-site", mode="navigate", method="GET")
    assert drive_sync(scope).passed


@pytest.mark.parametrize(
    "scope",
    [
        make_scope(site="cross-site", mode="navigate", method="POST"),
        make_scope(site="cross-site", mode="cors", method="GET"),
        make_scope(site="same-site", mode="cors", method="POST"),
        make_scope(site="cross-site"),
    ],
)
def test_cross_site_state_changes_rejected(scope):
    rec = drive_sync(scope)
    assert not rec.passed
    assert rec.status == 403
    assert json.loads(rec.body)["error"]


def test_websocket_scopes_pass_through():
    scope = {"type": "websocket", "headers": [(b"sec-fetch-site", b"cross-site")]}
    assert drive_sync(scope).passed
