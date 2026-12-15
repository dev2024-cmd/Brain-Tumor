"""Lightweight server-side Supabase PostgREST client for FastAPI + Vercel."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


BASE_DIR = Path(__file__).resolve().parent.parent


def _load_local_env_if_needed() -> None:
    """Populate os.environ from .env / .env.local during local runs without overwriting set vars."""
    for fname in (".env", ".env.local"):
        env_path = BASE_DIR / fname
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def get_supabase_config() -> Optional[Dict[str, str]]:
    """Return Supabase URL and service-role key if configured in environment."""
    _load_local_env_if_needed()
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.environ.get("SUPABASE_SECRET_KEY", "").strip()
    )
    if not url or not key:
        return None
    return {"url": url, "key": key}


def is_supabase_configured() -> bool:
    return get_supabase_config() is not None


def _headers(api_key: str, prefer: Optional[str] = None) -> Dict[str, str]:
    hdrs = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if prefer:
        hdrs["Prefer"] = prefer
    return hdrs


def check_supabase_connection() -> Dict[str, Any]:
    """Check whether Supabase is configured and reachable."""
    cfg = get_supabase_config()
    if not cfg:
        return {"configured": False, "connected": False, "reason": "SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not set"}
    try:
        resp = requests.get(
            f"{cfg['url']}/rest/v1/predictions?select=id&limit=1",
            headers=_headers(cfg["key"]),
            timeout=5,
        )
        if resp.status_code == 200:
            return {"configured": True, "connected": True}
        return {"configured": True, "connected": False, "reason": f"HTTP {resp.status_code}: {resp.text[:160]}"}
    except Exception as exc:
        return {"configured": True, "connected": False, "reason": str(exc)}


def insert_prediction(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert a prediction record into public.predictions."""
    cfg = get_supabase_config()
    if not cfg:
        return None
    try:
        resp = requests.post(
            f"{cfg['url']}/rest/v1/predictions",
            headers=_headers(cfg["key"], prefer="return=representation"),
            json=record,
            timeout=5,
        )
        if resp.status_code in (200, 201):
            rows = resp.json()
            return rows[0] if isinstance(rows, list) and rows else None
    except Exception:
        return None
    return None


def insert_custom_sweep(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert an uploaded/custom sweep into public.custom_sweeps."""
    cfg = get_supabase_config()
    if not cfg:
        return None
    try:
        resp = requests.post(
            f"{cfg['url']}/rest/v1/custom_sweeps",
            headers=_headers(cfg["key"], prefer="return=representation"),
            json=record,
            timeout=5,
        )
        if resp.status_code in (200, 201):
            rows = resp.json()
            return rows[0] if isinstance(rows, list) and rows else None
    except Exception:
        return None
    return None


def list_predictions(limit: int = 100) -> List[Dict[str, Any]]:
    """Fetch recent prediction history from public.predictions."""
    cfg = get_supabase_config()
    if not cfg:
        return []
    try:
        resp = requests.get(
            f"{cfg['url']}/rest/v1/predictions?select=*&order=created_at.desc&limit={int(limit)}",
            headers=_headers(cfg["key"]),
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data if isinstance(data, list) else []
    except Exception:
        return []
    return []


def clear_predictions() -> bool:
    """Delete all rows from public.predictions and public.custom_sweeps."""
    cfg = get_supabase_config()
    if not cfg:
        return False
    try:
        r1 = requests.delete(
            f"{cfg['url']}/rest/v1/predictions?id=gt.0",
            headers=_headers(cfg["key"]),
            timeout=5,
        )
        r2 = requests.delete(
            f"{cfg['url']}/rest/v1/custom_sweeps?id=gt.0",
            headers=_headers(cfg["key"]),
            timeout=5,
        )
        return r1.status_code in (200, 204) and r2.status_code in (200, 204)
    except Exception:
        return False
