"""Live UK postcode validation against Postcodes.io (free, Royal Mail data).

Used by dictation.py to check a decoded postcode candidate before the agent reads it back.
All calls are async with a short timeout and an LRU cache; if the API is unreachable the
result is "unknown" and the call continues exactly as before (graceful offline fallback).
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from typing import Any

import httpx
from loguru import logger

BASE = "https://api.postcodes.io"
TIMEOUT_S = 0.6
_CACHE_MAX = 512
_cache: "OrderedDict[str, Any]" = OrderedDict()
_client: httpx.AsyncClient | None = None


def _norm(pc: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (pc or "").upper())


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT_S), headers={"User-Agent": "mlx-voice-desk/1.0"})
    return _client


def _cache_get(key: str):
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    return None


def _cache_put(key: str, val) -> None:
    _cache[key] = val
    _cache.move_to_end(key)
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)


def _place(rec: dict) -> str:
    district = rec.get("admin_district") or rec.get("parish") or ""
    region = rec.get("region") or rec.get("country") or ""
    if district and region and region != district:
        return f"{district}, {region}"
    return district or region or "the UK"


async def lookup(pc: str) -> dict:
    """Return {status: valid|invalid|unknown, postcode, place, district, region}."""
    key = "L:" + _norm(pc)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    t0 = time.perf_counter()
    try:
        r = await asyncio.wait_for(_get_client().get(f"{BASE}/postcodes/{_norm(pc)}"), TIMEOUT_S + 0.1)
        if r.status_code == 200:
            rec = (r.json() or {}).get("result") or {}
            res = {"status": "valid", "postcode": rec.get("postcode") or _norm(pc), "place": _place(rec),
                   "district": rec.get("admin_district") or "", "region": rec.get("region") or "",
                   "country": rec.get("country") or ""}
        elif r.status_code == 404:
            res = {"status": "invalid", "postcode": _norm(pc)}
        else:
            res = {"status": "unknown", "postcode": _norm(pc)}
    except Exception as exc:
        logger.warning(f"[POSTCODES] lookup {pc!r} failed ({type(exc).__name__}: {exc}); offline fallback")
        return {"status": "unknown", "postcode": _norm(pc)}
    res["ms"] = round((time.perf_counter() - t0) * 1000)
    if res["status"] != "unknown":
        _cache_put(key, res)
    return res


async def search(prefix: str, limit: int = 5) -> list[dict]:
    key = f"S:{_norm(prefix)}:{limit}"
    hit = _cache_get(key)
    if hit is not None:
        return hit
    try:
        r = await asyncio.wait_for(
            _get_client().get(f"{BASE}/postcodes", params={"q": _norm(prefix), "limit": limit}), TIMEOUT_S + 0.1)
        if r.status_code != 200:
            return []
        out = [{"postcode": x.get("postcode"), "place": _place(x)} for x in ((r.json() or {}).get("result") or [])]
    except Exception as exc:
        logger.warning(f"[POSTCODES] search {prefix!r} failed ({type(exc).__name__}: {exc})")
        return []
    _cache_put(key, out)
    return out


_SWAP = {"8": "EB", "E": "8", "B": "8", "0": "O", "O": "0", "1": "IL", "I": "1", "L": "1",
         "5": "S", "S": "5F", "F": "S", "2": "Z", "Z": "2", "4": "A", "A": "4", "9": "Y", "Y": "9",
         "D": "T", "T": "D", "M": "N", "N": "M", "P": "B", "V": "B", "3": "E", "6": "8"}


def phonetic_variants(pc: str, limit: int = 24) -> list[str]:
    """Single-character confusions (8<->E, 0<->O, ...) that still look like UK postcodes."""
    from dictation import valid_pc_complete

    s = _norm(pc)
    out: list[str] = []
    for i, ch in enumerate(s):
        for rep in _SWAP.get(ch, ""):
            v = s[:i] + rep + s[i + 1:]
            if v != s and v not in out and valid_pc_complete(v):
                out.append(v)
    return out[:limit]


async def suggest(pc: str) -> list[str]:
    """Existing postcodes close to an invalid candidate (phonetic variants first, then prefix search)."""
    variants = phonetic_variants(pc)
    found: list[str] = []
    if variants:
        res = await asyncio.gather(*(lookup(v) for v in variants), return_exceptions=True)
        for v, r in zip(variants, res):
            if isinstance(r, dict) and r.get("status") == "valid":
                found.append(r.get("postcode") or v)
    s = _norm(pc)
    for pref in (s[:4], s[:3]):
        if len(found) >= 3 or len(pref) < 3:
            continue
        for x in await search(pref, 5):
            if x["postcode"] and x["postcode"] not in found:
                found.append(x["postcode"])
    return found[:4]


CITY_HINTS = {
    "london": ["london"],
    "manchester": ["manchester"],
    "sheffield": ["sheffield"],
    "birmingham": ["birmingham"],
    "leeds": ["leeds"],
    "liverpool": ["liverpool"],
    "glasgow": ["glasgow"],
    "edinburgh": ["edinburgh"],
    "bristol": ["bristol"],
    "cardiff": ["cardiff"],
    "newcastle": ["newcastle"],
    "nottingham": ["nottingham"],
    "leicester": ["leicester"],
    "bradford": ["bradford"],
    "salford": ["salford"],
    "stockport": ["stockport"],
    "bolton": ["bolton"],
    "oldham": ["oldham"],
    "preston": ["preston"],
    "york": ["york"],
    "coventry": ["coventry"],
    "reading": ["reading"],
    "oxford": ["oxford"],
    "cambridge": ["cambridge"],
    "southampton": ["southampton"],
    "portsmouth": ["portsmouth"],
    "brighton": ["brighton"],
    "scotland": ["scotland"],
    "wales": ["wales"],
}


def cities_mentioned(text: str) -> list[str]:
    t = (text or "").lower()
    return [c for c in CITY_HINTS if re.search(rf"\b{c}\b", t)]


def city_matches(city: str, rec: dict) -> bool:
    blob = " ".join(str(rec.get(k) or "") for k in ("district", "region", "country", "place")).lower()
    return any(h in blob for h in CITY_HINTS.get(city, [city]))
