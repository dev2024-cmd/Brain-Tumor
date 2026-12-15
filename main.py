"""Root ASGI entrypoint for Vercel zero-config FastAPI deployment."""

from backend.main import app

__all__ = ["app"]
