"""Fetch-Metadata CSRF hardening for the Chainlit server.

Browsers attach ``Sec-Fetch-Site`` / ``Sec-Fetch-Mode`` headers to every
request. Following the sibling-isolation pattern, we reject requests that
arrive from a different site - including same-site siblings behind a shared
reverse proxy - unless they are user-initiated top-level GET navigations,
which is how OAuth providers redirect back after login.

Requests without Fetch-Metadata headers (curl, health checks, older browsers)
pass through unchanged, so nothing breaks outside a browser.
"""

from observability import get_logger

logger = get_logger("middleware")

_ALLOWED_SITES = ("none", "same-origin")


class SameSiteGuardMiddleware:
    """Pure-ASGI middleware rejecting cross-site non-navigation requests."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not self._allows(scope):
            logger.warning(
                f"Rejected cross-site request | method={scope.get('method')} "
                f"path={scope.get('path')}"
            )
            await self._reject(send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _headers(scope) -> dict:
        return {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", []) or []
        }

    @classmethod
    def _allows(cls, scope) -> bool:
        site = cls._headers(scope).get("sec-fetch-site")
        if site is None or site.lower() in _ALLOWED_SITES:
            return True
        # Cross-site/same-site: only top-level user navigations may through
        # (OAuth redirect-back lands here).
        mode = cls._headers(scope).get("sec-fetch-mode", "").lower()
        return scope.get("method") == "GET" and mode == "navigate"

    @staticmethod
    async def _reject(send) -> None:
        body = b'{"error": "cross-site request rejected"}'
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def install_same_site_guard() -> bool:
    """Attach the guard to the running Chainlit FastAPI app. Best-effort."""
    try:
        from chainlit.server import app as chainlit_app

        # Outermost wrap: run before CORS/auth so rejection costs nothing.
        chainlit_app.add_middleware(SameSiteGuardMiddleware)
        logger.info("SameSite guard installed on Chainlit server")
        return True
    except Exception as e:
        logger.warning(f"SameSite guard not installed ({e}); continuing unguarded")
        return False
