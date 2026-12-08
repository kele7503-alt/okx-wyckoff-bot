"""All-in-One OKX V5 Wyckoff × Naked K-Line Self-Evolving Mobile PWA Server."""

from __future__ import annotations
import base64
import hashlib
import hmac
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

# =============================================================================
# 1. Naked K-Line (Price Action) & Wyckoff Quantitative Engine
# =============================================================================
def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(period, min_periods=1).mean()


def prepare_signals(df: pd.DataFrame, wick_ratio: float = 2.0, tr_lookback: int = 20, rvol_threshold: float = 1.5) -> pd.DataFrame:
    out = df.copy()
    o, h, l, c, v = out["open"], out["high"], out["low"], out["close"], out["volume"]
    body = (c - o).abs()
    full_range = (h - l).replace(0, np.nan)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    atr = compute_atr(out, 14)
    out["atr"] = atr

    valid = full_range >= (atr * 0.45)
    safe_body = np.maximum(body, full_range * 0.08)
    close_pos = ((c - l) / full_range).fillna(0.5)

    out["bull_pinbar"] = valid & (lower_wick >= safe_body * wick_ratio) & (upper_wick <= full_range * 0.25) & (close_pos >= 0.62)
    out["bear_pinbar"] = valid & (upper_wick >= safe_body * wick_ratio) & (lower_wick <= full_range * 0.25) & (close_pos <= 0.38)

    po, pc = o.shift(1), c.shift(1)
    pbody = (pc - po).abs()
    out["bull_engulfing"] = valid & (pc < po) & (c > o) & (c >= po) & (o <= pc) & (body >= pbody * 1.05)
    out["bear_engulfing"] = valid & (pc > po) & (c < o) & (c <= po) & (o >= pc) & (body >= pbody * 1.05)
    out["inside_bar"] = (h < h.shift(1)) & (l > l.shift(1))
    ib_bull = out["inside_bar"].shift(1).fillna(False) & (c > h.shift(2))
    ib_bear = out["inside_bar"].shift(1).fillna(False) & (c < l.shift(2))

    avg_vol = v.rolling(20, min_periods=5).mean().replace(0, np.nan)
    avg_sp = full_range.rolling(20, min_periods=5).mean().replace(0, np.nan)
    out["rvol"] = (v / avg_vol).fillna(1.0)
    out["rel_spread"] = (full_range / avg_sp).fillna(1.0)
    out["vsa_absorption"] = (out["rvol"] >= rvol_threshold) & (out["rel_spread"] <= 0.85)
    out["tr_high"] = h.rolling(tr_lookback, min_periods=10).max().shift(1)
    out["tr_low"] = l.rolling(tr_lookback, min_periods=10).min().shift(1)
    out["tr_mid"] = (out["tr_high"] + out["tr_low"]) / 2.0
    ema20, ema50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()

    pa_sig, pa_pat, w_ev, w_ph = [], [], [], []
    for i in range(len(out)):
        r = out.iloc[i]
        if r["bull_pinbar"]: pa_sig.append("LONG"); pa_pat.append("Bull Pin Bar")
        elif r["bull_engulfing"]: pa_sig.append("LONG"); pa_pat.append("Bull Engulfing")
        elif ib_bull.iloc[i]: pa_sig.append("LONG"); pa_pat.append("Inside Bar Breakout (Long)")
        elif r["bear_pinbar"]: pa_sig.append("SHORT"); pa_pat.append("Bear Pin Bar")
        elif r["bear_engulfing"]: pa_sig.append("SHORT"); pa_pat.append("Bear Engulfing")
        elif ib_bear.iloc[i]: pa_sig.append("SHORT"); pa_pat.append("Inside Bar Breakout (Short)")
        else: pa_sig.append("NONE"); pa_pat.append("")

        tr_h, tr_l, tr_m = r["tr_high"], r["tr_low"], r["tr_mid"]
        hi, lo, cl, op, rv, rs, cp = r["high"], r["low"], r["close"], r["open"], r["rvol"], r["rel_spread"], close_pos.iloc[i]
        ev = ""
        if not np.isnan(tr_h) and not np.isnan(tr_l):
            if lo < tr_l and cl > tr_l and cp >= 0.55: ev = "SPRING"
            elif hi > tr_h and cl < tr_h and cp <= 0.45: ev = "UTAD"
            elif cl > tr_h and rv >= rvol_threshold and cp >= 0.65: ev = "SOS"
            elif cl < tr_l and rv >= rvol_threshold and cp <= 0.35: ev = "SOW"
            elif rv >= rvol_threshold * 1.4 and rs >= 1.5 and cl < op and cp >= 0.35: ev = "SC"
            elif rv >= rvol_threshold * 1.4 and rs >= 1.5 and cl > op and cp <= 0.65: ev = "BC"

        if ev in ("SPRING", "SC"): ph = "ACCUMULATION"
        elif ev in ("UTAD", "BC"): ph = "DISTRIBUTION"
        elif ev == "SOS" or (cl > ema20.iloc[i] > ema50.iloc[i]): ph = "MARKUP"
        elif ev == "SOW" or (cl < ema20.iloc[i] < ema50.iloc[i]): ph = "MARKDOWN"
        else: ph = "ACCUMULATION" if (not np.isnan(tr_m) and cl <= tr_m) else "DISTRIBUTION"
        w_ev.append(ev); w_ph.append(ph)

    out["pa_signal"], out["pa_pattern"], out["wyckoff_event"], out["wyckoff_phase"] = pa_sig, pa_pat, w_ev, w_ph
    return out


@dataclass
class StrategyConfig:
    version: str = "v1.0"
    risk_per_trade: float = 0.01
    reward_risk_ratio: float = 2.5
    max_daily_drawdown: float = 0.05
    pinbar_wick_ratio: float = 2.0
    rvol_threshold: float = 1.5
    tr_lookback: int = 20
    min_confluence_score: int = 65


class OKXV5Client:
    def __init__(self, simulated: bool = True):
        self.api_key = os.getenv("OKX_API_KEY", "")
        self.api_secret = os.getenv("OKX_API_SECRET", "")
        self.passphrase = os.getenv("OKX_PASSPHRASE", "")
        self.simulated = simulated
        self.base_url = os.getenv("OKX_BASE_URL", "https://www.okx.com").rstrip("/")

    def sign(self, ts: str, method: str, path: str, body: str = "") -> str:
        mac = hmac.new(self.api_secret.encode(), f"{ts}{method.upper()}{path}{body}".encode(), hashlib.sha256)
        return base64.b64encode(mac.digest()).decode()

    def _request(self, method: str, path: str, params: dict | None = None, payload: dict | None = None, private: bool = False) -> dict[str, Any]:
        q = ("?" + "&".join(f"{k}={v}" for k, v in params.items())) if params else ""
        req_path = f"{path}{q}"
        body = json.dumps(payload, separators=(",", ":")) if payload else ""
        headers = {"Content-Type": "application/json"}
        if self.simulated:
            headers["x-simulated-trading"] = "1"
        if private:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            headers.update({"OK-ACCESS-KEY": self.api_key, "OK-ACCESS-SIGN": self.sign(ts, method, req_path, body), "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self.passphrase})
        resp = requests.request(method, f"{self.base_url}{req_path}", headers=headers, data=body or None, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        if str(data.get("code")) != "0":
            raise RuntimeError(f"OKX Error {data.get('code')}: {data.get('msg')}")
        return data

    def fetch_candles(self, inst_id: str = "BTC-USDT-SWAP", bar: str = "1H", limit: int = 200) -> pd.DataFrame:
        res = self._request("GET", "/api/v5/market/candles", params={"instId": inst_id, "bar": bar, "limit": min(limit, 300)}, private=False)
        rows = list(reversed(res.get("data", [])))
        return pd.DataFrame([
            {"timestamp": datetime.fromtimestamp(int(r[0]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
             "open": float(r[1]), "high": float(r[2]), "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])}
            for r in rows
        ])


# =============================================================================
# 2. FastAPI Mobile PWA Server
# =============================================================================
app = FastAPI(title="Wyckoff × 裸K · OKX 手机端自进化交易终端", version="3.1.0")
CURRENT_CFG = StrategyConfig()


@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "name": "Wyckoff × 裸K · OKX 交易终端",
        "short_name": "OKX裸K终端",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#090d16",
        "theme_color": "#10b981",
    })


@app.get("/api/status")
def status():
    return {
        "ok": True,
        "exchange": "OKX V5",
        "trading_mode": os.getenv("TRADING_MODE", "okx_demo"),
        "inst_id": os.getenv("OKX_INST_ID", "BTC-USDT-SWAP"),
        "strategy_version": CURRENT_CFG.version,
        "api_configured": bool(os.getenv("OKX_API_KEY") and os.getenv("OKX_API_SECRET") and os.getenv("OKX_PASSPHRASE")),
    }


@app.get("/api/okx/ping")
def ping_okx(inst_id: str = "BTC-USDT-SWAP", bar: str = "1H"):
    try:
        df = OKXV5Client(simulated=os.getenv("OKX_SIMULATED", "true").lower() == "true").fetch_candles(inst_id, bar, 5)
        return {"ok": True, "inst_id": inst_id, "latest": df.iloc[-1].to_dict() if len(df) else {}}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/", response_class=HTMLResponse)
def home():
    idx = Path(__file__).parent / "index.html"
    return idx.read_text(encoding="utf-8") if idx.exists() else "<h1>OKX Wyckoff Terminal</h1>"
