import os
import asyncio
import json
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import warnings
import re
import requests
import httpx
import websockets
import numpy as np
import pandas as pd
import time
import random
from typing import List, Optional
import math
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, Depends
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
import dotenv

dotenv.load_dotenv()

# -------------------- 텔레그램 & 디스코드 알림 세팅 --------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_SQUEEZE_COOLDOWN_SEC = int(os.getenv("TELEGRAM_SQUEEZE_COOLDOWN_SEC", "14400"))  # 기본 4시간 중복 방지
TELEGRAM_VOL_COOLDOWN_SEC = int(os.getenv("TELEGRAM_VOL_COOLDOWN_SEC", "7200"))  # 거래량 급증 기본 2시간 중복 방지
TELEGRAM_GLOBAL_COOLDOWN_SEC = int(os.getenv("TELEGRAM_GLOBAL_COOLDOWN_SEC", "1800"))  # 텔레그램 전체 최소 발송 간격 (기본 30분)
TELEGRAM_ALERT_MIN_SCORE = float(os.getenv("TELEGRAM_ALERT_MIN_SCORE", "45.0"))

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
DISCORD_SQUEEZE_COOLDOWN_SEC = int(os.getenv("DISCORD_SQUEEZE_COOLDOWN_SEC", "3600"))  # 디스코드 스퀴즈 1시간
DISCORD_VOL_COOLDOWN_SEC = int(os.getenv("DISCORD_VOL_COOLDOWN_SEC", "1800"))  # 디스코드 거래량 30분
DISCORD_OB_COOLDOWN_SEC = int(os.getenv("DISCORD_OB_COOLDOWN_SEC", "1800"))  # 디스코드 호가 이상 30분
TELEGRAM_OB_COOLDOWN_SEC = int(os.getenv("TELEGRAM_OB_COOLDOWN_SEC", "7200"))  # 텔레그램 호가 이상 2시간

_squeeze_alert_history: dict[str, dict] = {}
_vol_alert_history: dict[str, float] = {}
_ob_alert_history: dict[str, float] = {}
_telegram_last_sent_ts: float = 0.0
_discord_squeeze_history: dict[str, dict] = {}
_discord_vol_history: dict[str, float] = {}
_discord_ob_history: dict[str, float] = {}

# -------------------- DB 세팅 --------------------
DATABASE_URL = os.getenv("dburl")
engine = create_async_engine(DATABASE_URL, echo=True) if DATABASE_URL else None
async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False) if engine else None

# -------------------- FastAPI 앱 --------------------
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# -------------------- 전역 상태 --------------------
trade_queues = defaultdict(lambda: {'BID': deque(maxlen=240), 'ASK': deque(maxlen=240)})
trade_counts = defaultdict(int)
trade_flow_buckets = defaultdict(lambda: deque(maxlen=21))
ORDER_FLOW_BUCKET_MS = 5 * 60 * 1000
ORDER_FLOW_BASELINE_BUCKETS = 3
orderbook_latest: dict[str, dict] = {}
orderbook_history = defaultdict(lambda: deque(maxlen=36))  # 10초 간격 약 6분 보관
_ob_last_sample_ts: dict[str, float] = {}
_ob_last_hist_ts: dict[str, float] = {}
krw_markets: List[str] = []
_collect_tasks_started = False

trend_cache = {}
cross_memory = {}

warnings.filterwarnings("ignore", message="Non-invertible starting MA parameters found. Using zeros as starting parameters.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================== 다중 타임프레임 Bollinger Collector 설정 ==========================
TOP30_ENDPOINT = os.getenv("TOP30_ENDPOINT", "http://hitoff.iptime.org/api/top30coins")

BB_TIMEFRAMES = [3, 5, 15, 30]   # 분 단위
BB_CANDLE_COUNT = 200
BB_SEMAPHORE_LIMIT = 8
BB_LOOP_INTERVAL = 180        # 3분

BB_PERIOD = 20
BB_K = 2
HHLL_PERIOD = 20
RSI_PERIOD = 14
ATR_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

bbtrend_cache = {
    "updated": None,
    "timeframes": {},
    "markets_used": [],
    "status": "initial"  # initial | ok | empty
}
_bb_collector_started = False
_FORCE_LOCK = asyncio.Lock()
_EMPTY_STREAK = 0
_EMPTY_FALLBACK_THRESHOLD = 3

# ===============================================================================================
# DB 종속 함수
# ===============================================================================================
async def get_db():
    if not async_session:
        yield None
        return
    async with async_session() as session:
        yield session

# ===============================================================================================
# 마켓 목록 수집
# ===============================================================================================
async def get_krw_markets() -> List[str]:
    url = "https://api.upbit.com/v1/market/all?isDetails=false"
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        markets = [m['market'] for m in resp.json() if m.get('market', '').startswith("KRW-")]
        return markets

def chunk_markets(markets: List[str], size: int = 50):
    for i in range(0, len(markets), size):
        yield markets[i:i + size]

# ===============================================================================================
# 실시간 체결 웹소켓 수집
# ===============================================================================================
async def upbit_collector(markets_chunk: List[str]):
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_fmt = [
        {"ticket": "mtPond"},
        {"type": "trade", "codes": markets_chunk},
    ]
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=20) as ws:
                await ws.send(json.dumps(subscribe_fmt))
                while True:
                    data = await ws.recv()
                    if isinstance(data, (bytes, bytearray)):
                        data = data.decode("utf-8")
                    trade = json.loads(data)

                    market = trade.get('code')
                    side = trade.get('ask_bid')
                    if not market or side not in ('BID', 'ASK'):
                        continue

                    volume = float(trade.get('trade_volume', 0.0) or 0.0)
                    price = float(trade.get('trade_price', 0.0) or 0.0)
                    amount = volume * price
                    trade_queues[market][side].append(amount)
                    trade_counts[market] += 1
                    timestamp_ms = int(trade.get('timestamp') or time.time() * 1000)
                    record_trade_flow(market, side, amount, timestamp_ms)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(1.0)


def record_orderbook_snapshot(ob: dict, now_ts: Optional[float] = None):
    """업비트 orderbook 메시지를 파싱하여 총량 및 현재가 근접 집중도를 기록합니다."""
    market = ob.get("code")
    units = ob.get("orderbook_units")
    if not market or not isinstance(units, list) or not units:
        return

    ts = now_ts if now_ts is not None else time.time()
    if ts - _ob_last_sample_ts.get(market, 0.0) < 1.5:
        return
    _ob_last_sample_ts[market] = ts

    best_ask = float(units[0].get("ask_price") or 0.0)
    best_bid = float(units[0].get("bid_price") or 0.0)
    if best_ask <= 0 or best_bid <= 0:
        return
    mid_price = (best_ask + best_bid) / 2.0
    near_upper = mid_price * 1.007  # 현재가 +0.7%
    near_lower = mid_price * 0.993  # 현재가 -0.7%

    total_bid_krw = 0.0
    total_ask_krw = 0.0
    near_bid_krw = 0.0
    near_ask_krw = 0.0

    for idx, u in enumerate(units):
        ap = float(u.get("ask_price") or 0.0)
        asize = float(u.get("ask_size") or 0.0)
        bp = float(u.get("bid_price") or 0.0)
        bsize = float(u.get("bid_size") or 0.0)

        ask_val = ap * asize
        bid_val = bp * bsize
        total_ask_krw += ask_val
        total_bid_krw += bid_val

        # 현재가 ±0.7% 이내이거나 최우선 1~2호가 물량을 근접 물량으로 집계
        if ap > 0 and (ap <= near_upper or idx < 2):
            near_ask_krw += ask_val
        if bp > 0 and (bp >= near_lower or idx < 2):
            near_bid_krw += bid_val

    total_krw = total_bid_krw + total_ask_krw
    if total_krw <= 0:
        return

    near_bid_ratio = (near_bid_krw / total_bid_krw * 100.0) if total_bid_krw > 0 else 0.0
    near_ask_ratio = (near_ask_krw / total_ask_krw * 100.0) if total_ask_krw > 0 else 0.0
    near_total_ratio = (near_bid_krw + near_ask_krw) / total_krw * 100.0
    bid_ask_ratio = (total_bid_krw / total_ask_krw) if total_ask_krw > 0 else 1.0

    snap = {
        "ts": ts,
        "mid_price": mid_price,
        "total_bid_krw": round(total_bid_krw, 0),
        "total_ask_krw": round(total_ask_krw, 0),
        "near_bid_ratio": round(near_bid_ratio, 1),
        "near_ask_ratio": round(near_ask_ratio, 1),
        "near_total_ratio": round(near_total_ratio, 1),
        "bid_ask_ratio": round(bid_ask_ratio, 2),
    }
    orderbook_latest[market] = snap

    if ts - _ob_last_hist_ts.get(market, 0.0) >= 10.0:
        _ob_last_hist_ts[market] = ts
        orderbook_history[market].append(snap)


def calculate_orderbook_signal(market: str) -> dict:
    """최근 호가 히스토리 대비 총량 급변 및 근접 호가 밀집도를 계산합니다."""
    curr = orderbook_latest.get(market)
    hist = list(orderbook_history.get(market, []))
    if not curr:
        return {"status": "no_data", "history_count": 0}

    # 직전 20초(2개) 제외한 최소 40초~5분 평균을 베이스라인으로 사용
    baseline = hist[:-2] if len(hist) >= 6 else hist[:-1]
    if len(baseline) < 3:
        return {
            "status": "collecting",
            "history_count": len(hist),
            **curr,
            "bid_change_pct": 0.0,
            "ask_change_pct": 0.0,
            "near_diff_pctp": 0.0,
        }

    avg_bid = sum(h["total_bid_krw"] for h in baseline) / len(baseline)
    avg_ask = sum(h["total_ask_krw"] for h in baseline) / len(baseline)
    avg_near = sum(h["near_total_ratio"] for h in baseline) / len(baseline)

    # 스푸핑 방어: 최근 2개 스냅샷 평균(약 10~20초 유지)과 현재값을 보수적으로 비교
    recent = hist[-2:] if len(hist) >= 2 else [curr]
    sustained_bid = min(curr["total_bid_krw"], sum(r["total_bid_krw"] for r in recent) / len(recent))
    sustained_ask = sum(r["total_ask_krw"] for r in recent) / len(recent)
    sustained_near = min(curr["near_total_ratio"], sum(r["near_total_ratio"] for r in recent) / len(recent))

    bid_change_pct = ((sustained_bid - avg_bid) / avg_bid * 100.0) if avg_bid > 0 else 0.0
    ask_change_pct = ((sustained_ask - avg_ask) / avg_ask * 100.0) if avg_ask > 0 else 0.0
    near_diff_pctp = sustained_near - avg_near

    return {
        "status": "ok",
        "history_count": len(hist),
        **curr,
        "bid_change_pct": round(bid_change_pct, 1),
        "ask_change_pct": round(ask_change_pct, 1),
        "near_diff_pctp": round(near_diff_pctp, 1),
    }


async def upbit_orderbook_collector(markets_chunk: List[str]):
    """업비트 실시간 호가(orderbook) 웹소켓 수집기"""
    uri = "wss://api.upbit.com/websocket/v1"
    subscribe_fmt = [
        {"ticket": "mtPond_ob"},
        {"type": "orderbook", "codes": markets_chunk},
    ]
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=20) as ws:
                await ws.send(json.dumps(subscribe_fmt))
                while True:
                    data = await ws.recv()
                    if isinstance(data, (bytes, bytearray)):
                        data = data.decode("utf-8")
                    ob = json.loads(data)
                    record_orderbook_snapshot(ob)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(1.5)

def _advance_trade_flow_buckets(market: str, current_bucket: int):
    buckets = trade_flow_buckets[market]
    if not buckets:
        buckets.append({"bucket": current_bucket, "BID": 0.0, "ASK": 0.0})
        return

    last_bucket = buckets[-1]["bucket"]
    if current_bucket > last_bucket:
        first_bucket = max(last_bucket + 1, current_bucket - 20)
        for bucket_id in range(first_bucket, current_bucket + 1):
            buckets.append({"bucket": bucket_id, "BID": 0.0, "ASK": 0.0})

def record_trade_flow(market: str, side: str, amount: float, timestamp_ms: int):
    bucket_id = timestamp_ms // ORDER_FLOW_BUCKET_MS
    _advance_trade_flow_buckets(market, bucket_id)

    for bucket in trade_flow_buckets[market]:
        if bucket["bucket"] == bucket_id:
            bucket[side] += amount
            break

def calculate_order_flow_signal(market: str, now_ms: Optional[int] = None) -> dict:
    current_bucket = (now_ms if now_ms is not None else int(time.time() * 1000)) // ORDER_FLOW_BUCKET_MS
    _advance_trade_flow_buckets(market, current_bucket)
    buckets = list(trade_flow_buckets[market])
    latest_closed_id = current_bucket - 1
    current = next((bucket for bucket in buckets if bucket["bucket"] == latest_closed_id), None)
    baseline = [bucket for bucket in buckets if bucket["bucket"] < latest_closed_id][-20:]

    result = {
        "buy_amount_krw": round(current["BID"], 0) if current else 0,
        "sell_amount_krw": round(current["ASK"], 0) if current else 0,
        "buy_volume_ratio": None,
        "sell_volume_ratio": None,
        "buy_spike": False,
        "sell_spike": False,
        "up_score": None,
        "down_score": None,
        "direction": "insufficient_data",
        "baseline_buckets": len(baseline),
    }
    if current is None or len(baseline) < ORDER_FLOW_BASELINE_BUCKETS:
        return result

    avg_buy = sum(bucket["BID"] for bucket in baseline) / len(baseline)
    avg_sell = sum(bucket["ASK"] for bucket in baseline) / len(baseline)
    buy_ratio = current["BID"] / avg_buy if avg_buy > 0 else None
    sell_ratio = current["ASK"] / avg_sell if avg_sell > 0 else None
    result["buy_volume_ratio"] = round(buy_ratio, 2) if buy_ratio is not None else None
    result["sell_volume_ratio"] = round(sell_ratio, 2) if sell_ratio is not None else None
    result["buy_spike"] = buy_ratio is not None and buy_ratio >= 2.0
    result["sell_spike"] = sell_ratio is not None and sell_ratio >= 2.0

    total_amount = current["BID"] + current["ASK"]
    flow_balance = (current["BID"] - current["ASK"]) / total_amount if total_amount > 0 else 0.0
    comparable_buy_ratio = min(buy_ratio if buy_ratio is not None else 1.0, 4.0)
    comparable_sell_ratio = min(sell_ratio if sell_ratio is not None else 1.0, 4.0)
    ratio_total = comparable_buy_ratio + comparable_sell_ratio
    ratio_balance = (comparable_buy_ratio - comparable_sell_ratio) / ratio_total if ratio_total else 0.0
    up_score = round(max(0.0, min(100.0, 50.0 + 50.0 * (0.7 * flow_balance + 0.3 * ratio_balance))), 1)
    result["up_score"] = up_score
    result["down_score"] = round(100.0 - up_score, 1)
    result["direction"] = "up" if up_score >= 55 else "down" if up_score <= 45 else "neutral"
    return result

async def reset_trade_counts():
    while True:
        now = datetime.now()
        if now.minute < 30:
            next_reset = now.replace(minute=30, second=0, microsecond=0)
        else:
            next_reset = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        sleep_seconds = (next_reset - now).total_seconds()
        await asyncio.sleep(sleep_seconds)
        for market in list(trade_counts.keys()):
            trade_counts[market] = 0

def get_top30_markets_internal(fallback_to_krw: bool = True) -> List[str]:
    """메모리(trade_queues, trade_counts)에서 최근 30분 매수대금 및 체결속도 기준 상위 30개 마켓을 직접 추출"""
    result = []
    for market in krw_markets:
        market_data = trade_queues.get(market)
        if not market_data:
            continue
        bid30 = round(sum(list(market_data['BID'])[-30:]), 0)
        if bid30 > 5_000_000:
            result.append(market)
    result.sort(key=lambda m: trade_counts.get(m, 0), reverse=True)
    top_markets = result[:30]
    if not top_markets and fallback_to_krw and krw_markets:
        return krw_markets[:30]
    return top_markets

# ===============================================================================================
# 보조 지표 계산 함수
# ===============================================================================================
def calculate_advanced_signals(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0, rsi_period: int = 14, atr_period: int = 14) -> dict:
    if len(df) < max(bb_period, rsi_period, atr_period) + 10:
        return None

    close = df['trade_price']
    high = df['high_price']
    low = df['low_price']
    vol = df['candle_acc_trade_volume']

    # 1. 볼린저 밴드
    ma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std(ddof=0)
    upper = ma + (std * bb_std)
    lower = ma - (std * bb_std)
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    band_width = (upper - lower) / ma.replace(0, np.nan)

    # 2. 거래량 폭증 (직전 20봉 평균 대비 200% 이상)
    vol_ma20 = vol.rolling(20).mean()
    curr_vol = vol.iloc[-1]
    prev_vol_avg = vol_ma20.iloc[-2]
    volume_ratio = (curr_vol / prev_vol_avg) if prev_vol_avg > 0 else 1.0
    is_volume_spike = volume_ratio >= 2.0

    # 3. RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # 4. RSI 약세 다이버전스
    is_bearish_div = False
    if high.iloc[-1] >= high.tail(15).max() * 0.99:
        prev_rsi_peak = rsi.tail(15).iloc[:-2].max()
        if pd.notna(prev_rsi_peak) and (rsi.iloc[-1] < prev_rsi_peak - 3.0):
            is_bearish_div = True

    # 5. ATR 및 손익비(Risk/Reward Ratio)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()

    curr_close = close.iloc[-1]
    curr_upper = upper.iloc[-1]
    curr_atr = atr.iloc[-1] if pd.notna(atr.iloc[-1]) else 0.0

    expected_profit = max(0.0, curr_upper - curr_close)
    expected_risk = max(curr_close * 0.005, curr_atr * 1.5)
    rr_ratio = expected_profit / expected_risk if expected_risk > 0 else 0.0

    # 6. 진입 시그널 판정
    pb_now, pb_prev = pct_b.iloc[-1], pct_b.iloc[-2]
    min_bw_20 = band_width.tail(20).min()
    is_squeeze = band_width.iloc[-1] <= (min_bw_20 * 1.15) if pd.notna(min_bw_20) else False
    bw_expanding = band_width.iloc[-1] > band_width.iloc[-2] if pd.notna(band_width.iloc[-1]) else False

    signal_status = "HOLD"
    reasons = []

    if is_squeeze and bw_expanding and (pb_now >= 0.8):
        if is_volume_spike and not is_bearish_div:
            signal_status = "STRONG_BUY"
            reasons.append("스퀴즈 탈출 + 거래량 폭증")
        elif not is_volume_spike:
            reasons.append("가짜 돌파 의심 (거래량 부족)")
    elif pb_prev < 0.5 and pb_now >= 0.5:
        if not is_bearish_div:
            if rr_ratio >= 1.5:
                signal_status = "BUY"
                reasons.append(f"중심선 돌파 (손익비 {rr_ratio:.2f})")
            else:
                reasons.append(f"손익비 미달 ({rr_ratio:.2f} < 1.5)")

    if is_bearish_div and pb_now >= 0.8:
        signal_status = "WARNING_SELL"
        reasons.append("RSI 약세 다이버전스 (고점 이탈 주의)")

    return {
        "price": curr_close,
        "pct_b": round(float(pb_now) * 100, 1) if pd.notna(pb_now) else 50.0,
        "volume_ratio": round(float(volume_ratio) * 100, 1),
        "is_vol_spike": is_volume_spike,
        "is_bearish_div": is_bearish_div,
        "atr": round(float(curr_atr), 2),
        "rr_ratio": round(float(rr_ratio), 2),
        "signal": signal_status,
        "reason": ", ".join(reasons) if reasons else "특이 패턴 없음"
    }

async def fetch_top30_from_api(max_retry: int = 3, retry_delay: float = 1.0) -> list:
    # 1. 내부 인메모리 최신 집계 활용 (자가 순환참조 방지 및 즉시 응답)
    internal_top = get_top30_markets_internal(fallback_to_krw=False)
    if internal_top:
        return internal_top

    # 2. 인메모리 데이터가 미축적된 초기 상태이고, 별도 외부 엔드포인트가 지정된 경우에만 외부 호출 시도
    is_loopback = any(h in (TOP30_ENDPOINT or "") for h in ("becog.iptime.org", "hitoff.iptime.org", "localhost", "127.0.0.1"))
    if TOP30_ENDPOINT and not is_loopback:
        for attempt in range(max_retry):
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    r = await client.get(TOP30_ENDPOINT)
                    if r.status_code == 200:
                        data = r.json()
                        markets = data.get("markets", [])
                        if markets:
                            return markets
            except Exception as e:
                print(f"[fetch_top30_from_api] attempt={attempt+1} error={e}")
            await asyncio.sleep(retry_delay)

    # 3. 폴백: 기본 KRW 마켓 상위 30개
    return krw_markets[:30] if krw_markets else []

async def fetch_candles_async(client: httpx.AsyncClient, market: str, unit: int, count: int) -> pd.DataFrame:
    url = f"https://api.upbit.com/v1/candles/minutes/{unit}"
    params = {"market": market, "count": count}
    r = await client.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    if not data:
        return pd.DataFrame()
    rows = []
    for item in reversed(data):
        rows.append({
            "dt": item["candle_date_time_kst"],
            "open": item["opening_price"],
            "high": item["high_price"],
            "low": item["low_price"],
            "close": item["trade_price"],
            "volume": item["candle_acc_trade_volume"],
            "timestamp": item["timestamp"]
        })
    df = pd.DataFrame(rows)
    df["dt"] = pd.to_datetime(df["dt"])
    df.set_index("dt", inplace=True)
    return df

async def check_btc_market_regime(client: httpx.AsyncClient) -> dict:
    """
    비트코인(KRW-BTC) 4H 및 1H 캔들을 분석하여 시장 레짐(Market Regime)을 판정한다.
    비트코인이 하락/약세장일 때는 모든 알트코인의 추천을 0개로 셧다운하여 연쇄 손절을 원천 차단한다.
    """
    url_4h = "https://api.upbit.com/v1/candles/minutes/240?market=KRW-BTC&count=30"
    url_1h = "https://api.upbit.com/v1/candles/minutes/60?market=KRW-BTC&count=30"
    try:
        r_4h = await client.get(url_4h, timeout=6.0)
        r_1h = await client.get(url_1h, timeout=6.0)
        if r_4h.status_code != 200 or r_1h.status_code != 200:
            return {"is_safe": True, "status": "UNKNOWN", "reason": "BTC API 조회 실패 (우회 통과)"}

        d_4h = r_4h.json()
        d_1h = r_1h.json()
        if not d_4h or not d_1h:
            return {"is_safe": True, "status": "UNKNOWN", "reason": "BTC 데이터 없음"}

        # 4시간봉 계산
        df_4h = pd.DataFrame(d_4h).iloc[::-1].reset_index(drop=True)
        c_4h = df_4h["trade_price"].astype(float)
        ma20_4h = c_4h.rolling(20).mean().iloc[-1]
        std20_4h = c_4h.rolling(20).std(ddof=0).iloc[-1]
        upper_4h = ma20_4h + (2.0 * std20_4h)
        lower_4h = ma20_4h - (2.0 * std20_4h)
        pct_b_4h = float((c_4h.iloc[-1] - lower_4h) / (upper_4h - lower_4h) * 100.0) if upper_4h != lower_4h else 50.0

        delta_4h = c_4h.diff()
        gain_4h = delta_4h.clip(lower=0).ewm(alpha=1/14, adjust=False).mean().iloc[-1]
        loss_4h = (-delta_4h.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().iloc[-1]
        rs_4h = gain_4h / loss_4h if loss_4h > 0 else 1.0
        rsi_4h = float(100.0 - (100.0 / (1.0 + rs_4h)))

        # 1시간봉 계산
        df_1h = pd.DataFrame(d_1h).iloc[::-1].reset_index(drop=True)
        c_1h = df_1h["trade_price"].astype(float)
        ma20_1h = c_1h.rolling(20).mean().iloc[-1]
        std20_1h = c_1h.rolling(20).std(ddof=0).iloc[-1]
        upper_1h = ma20_1h + (2.0 * std20_1h)
        lower_1h = ma20_1h - (2.0 * std20_1h)
        pct_b_1h = float((c_1h.iloc[-1] - lower_1h) / (upper_1h - lower_1h) * 100.0) if upper_1h != lower_1h else 50.0

        # 위험 조건 판단 (하나라도 충족 시 하락/위험장 판정)
        danger_reasons = []
        if pct_b_4h < 48.0:
            danger_reasons.append(f"BTC 4H 20MA 하회(%B: {pct_b_4h:.1f}%)")
        if rsi_4h < 44.0:
            danger_reasons.append(f"BTC 4H RSI 약세({rsi_4h:.1f})")
        if pct_b_1h < 35.0:
            danger_reasons.append(f"BTC 1H 급락/단기 투매(%B: {pct_b_1h:.1f}%)")

        is_safe = (len(danger_reasons) == 0)
        status = "BULL_SAFE" if is_safe else "BEAR_DANGER"
        reason_str = "비트코인 추세 양호" if is_safe else " & ".join(danger_reasons)

        return {
            "is_safe": is_safe,
            "status": status,
            "btc_price": float(c_4h.iloc[-1]),
            "btc_4h_pct_b": round(pct_b_4h, 1),
            "btc_4h_rsi": round(rsi_4h, 1),
            "btc_1h_pct_b": round(pct_b_1h, 1),
            "reason": reason_str
        }
    except Exception as e:
        return {"is_safe": True, "status": "UNKNOWN", "reason": f"BTC 분석 오류: {e}"}

def evaluate_coin_recommendation(
    market: str,
    tf_results: dict,
    trade_activity: Optional[dict] = None,
    order_flow: Optional[dict] = None,
    btc_safe: bool = True
) -> Optional[dict]:
    # [안전장치 0: 비트코인 마켓 레짐] 비트코인이 하락/약세장이면 모든 알트 추천 100% 셧다운
    if not btc_safe:
        return None

    daily = tf_results.get("1d")
    h4 = tf_results.get("4h")
    m30 = tf_results.get("30m")
    m10 = tf_results.get("10m")

    if not (daily and h4 and m30 and m10):
        return None

    # [안전장치 1: 대추세 정배열 필수 조건 - 손절 최소화 핵심!]
    # 일봉과 4시간봉 모두 볼린저 중심선(20MA) 상단(%B >= 50%)에 위치한 확고한 상승 추세 코인만 매수 허용
    if daily.get("pct_b", 0.0) < 50.0 or h4.get("pct_b", 0.0) < 50.0:
        return None

    # [안전장치 2: 최고점 과열(상투) 차단]
    # 일봉 %B > 105% (볼밴 상단 돌파 과열) 또는 일봉/4H RSI >= 75인 경우 진입 금지
    daily_rsi = daily.get("rsi", 50.0)
    h4_rsi = h4.get("rsi", 50.0)
    if daily.get("pct_b", 50.0) > 105.0 or daily_rsi >= 74.0 or h4_rsi >= 75.0:
        return None

    # [안전장치 3: RSI 약세 다이버전스(고점 이탈 조짐) 차단]
    if m10.get("is_bearish_div") or m30.get("is_bearish_div") or h4.get("is_bearish_div"):
        return None

    # [안전장치 4: 오더 플로우(실체결) 매도 폭탄 감지 시 탈락]
    if order_flow:
        if order_flow.get("sell_spike") is True or order_flow.get("direction") == "down":
            return None
        if order_flow.get("down_score") is not None and order_flow["down_score"] >= 55.0:
            return None

    # [안전장치 5: 유동성 부족 코인(호가 얇아 급락하는 잡코인) 제외]
    if trade_activity:
        if trade_activity.get("activity_level") == "cold" or trade_activity.get("trade_count_10m", 0) < 25:
            return None

    # [안전장치 6: 30분봉 필수 주력 트리거 - 10분봉 단독 휩쏘(거짓 돌파) 배제!]
    # 30분봉에서 BUY 또는 STRONG_BUY가 확인된 종목만 승인
    if m30.get("signal") not in ("BUY", "STRONG_BUY"):
        return None
    trigger_tf = m30

    # [안전장치 7: 윗꼬리 피뢰침(설거지 음봉/밀림 캔들) 차단]
    # 고점 대비 현재가가 3.0% 이상 밀렸다면 윗꼬리 달린 매도세 장악 상태
    high_p = trigger_tf.get("high", trigger_tf["price"])
    if high_p > 0 and (high_p - trigger_tf["price"]) / high_p >= 0.030:
        return None

    # [안전장치 8: 손익비 필터 상향 (최소 1.6 이상)]
    if trigger_tf.get("rr_ratio", 0) < 1.6:
        return None

    # [안전장치 9: 거래량 폭증 배수 (최소 200% 이상)]
    if trigger_tf.get("volume_ratio", 0) < 200.0:
        return None

    # [안전 손절가(Stop-Loss) 자동 계산: 30분봉 진동폭 기준 1파동 복구형]
    current_price = trigger_tf["price"]
    atr_val = trigger_tf.get("atr", current_price * 0.02)
    stop_loss_price = max(current_price * 0.965, current_price - (atr_val * 1.2))
    stop_loss_pct = round(((stop_loss_price - current_price) / current_price) * 100, 2)

    score = (trigger_tf["volume_ratio"] / 100.0) * 1.5 + trigger_tf["rr_ratio"]

    return {
        "market": market,
        "current_price": current_price,
        "recommend_type": trigger_tf["signal"],
        "trigger_timeframe": "30m",
        "volume_surge": f"{trigger_tf['volume_ratio']}%",
        "rr_ratio": f"1:{trigger_tf['rr_ratio']}",
        "stop_loss_price": round(stop_loss_price, 2),
        "stop_loss_pct": f"{stop_loss_pct}%",
        "reason": trigger_tf["reason"],
        "priority_score": round(score, 2)
    }


def evaluate_squeeze_radar(
    market: str,
    tf_results: dict,
    trade_activity: Optional[dict] = None,
    order_flow: Optional[dict] = None
) -> Optional[dict]:
    """
    오일러(EUL/KRW) 패턴과 같이 30분봉 기준 초고압 스퀴즈(볼린저밴드 수축) 후
    상단 압박 및 거래량 시동이 걸리는 선제적 폭발 가능 종목을 탐지합니다.
    """
    m30 = tf_results.get("30m")
    m10 = tf_results.get("10m")
    h1 = tf_results.get("1h")
    if not m30:
        return None

    bw_30m = m30.get("bw_pct", 99.0)
    bw_rank_30m = m30.get("bw_rank_pct", 100.0)
    sq_bars_30m = m30.get("squeeze_bars", 0)
    pb_30m = m30.get("pct_b", 0.0)
    chg_24h = h1.get("change_24b_pct", 0.0) if h1 else m30.get("change_24b_pct", 0.0)

    # 1. 초고도 밴드 수축 확인 (30분봉 기준: 5~6시간 이상 극단적 압축)
    is_extreme_bw = (bw_30m <= 6.0 and sq_bars_30m >= 10)
    is_relative_squeeze = (bw_30m <= 8.5 and bw_rank_30m <= 30.0 and sq_bars_30m >= 12)
    if not (is_extreme_bw or is_relative_squeeze):
        return None

    # 2. 이미 35% 이상 급등한 추격 구간 제외 (선제 포착 목적)
    if chg_24h >= 35.0:
        return None

    # 3. 바닥 탈출 & 상단 압박 (초고압 스퀴즈에서는 소폭 상승만으로도 %B가 120~180%까지 치솟을 수 있음)
    pb_10m = m10.get("pct_b", 0.0) if m10 else 0.0
    if not ((50.0 <= pb_30m <= 200.0) or (45.0 <= pb_30m < 50.0 and pb_10m >= 65.0)):
        return None

    # 4. 거래량 시동 또는 매수 체결 유입 확인 (30m 메인 + 10m 초동 보조)
    vol_30m = m30.get("volume_ratio", 0.0)
    vol_10m = m10.get("volume_ratio", 0.0) if m10 else 0.0
    max_vol = max(vol_30m, vol_10m)
    buy_flow_up = bool(
        order_flow and (order_flow.get("buy_spike") is True or order_flow.get("direction") == "up")
    )
    if not (max_vol >= 110.0 or buy_flow_up or pb_30m >= 65.0):
        return None

    # 단계 판정
    if pb_30m >= 85.0 and max_vol >= 180.0:
        stage = "IGNITION"
        stage_label = "돌파 시동"
    else:
        stage = "PRE_BREAKOUT"
        stage_label = "스퀴즈 응축"

    # 우선순위 점수 산정 (밴드폭이 좁고 수축 기간이 길며 거래량 시동이 걸릴수록 고득점)
    radar_score = (
        (10.0 - min(bw_30m, 10.0)) * 3.5
        + min(sq_bars_30m, 40) * 0.4
        + max(0.0, pb_30m - 45.0) * 0.3
        + min(max_vol / 100.0, 5.0) * 4.0
        + (5.0 if buy_flow_up else 0.0)
    )

    return {
        "market": market,
        "timeframe": "30m",
        "stage": stage,
        "stage_label": stage_label,
        "bw_30m_pct": bw_30m,
        "bw_rank_30m_pct": bw_rank_30m,
        "squeeze_bars_30m": sq_bars_30m,
        "pct_b_30m": pb_30m,
        "change_24h_pct": chg_24h,
        "vol_ratio_max": round(max_vol, 1),
        "score": round(radar_score, 1),
        "reason": f"30m 밴드폭 {bw_30m:.1f}%({sq_bars_30m}봉 수축) · %B {pb_30m:.0f}% · 거래량 {max_vol:.0f}%"
    }


async def send_telegram_message(client: httpx.AsyncClient, text: str) -> bool:
    """설정된 텔레그램 봇과 채팅방(콤마 구분 다중 지원)으로 HTML 메시지를 발송합니다."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    chat_ids = [cid.strip() for cid in TELEGRAM_CHAT_ID.split(",") if cid.strip()]
    if not chat_ids:
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    all_ok = True
    for chat_id in chat_ids:
        try:
            resp = await client.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=8.0,
            )
            if resp.status_code != 200:
                print(f"[TELEGRAM][WARN] 발송 실패(chat_id={chat_id}, status={resp.status_code}): {resp.text[:200]}")
                all_ok = False
        except Exception as e:
            print(f"[TELEGRAM][ERR] 발송 오류(chat_id={chat_id}): {e}")
            all_ok = False
    return all_ok


def _filter_squeeze_targets(
    all_results: list,
    history: dict,
    cooldown_sec: int,
    now_ts: float
) -> list:
    candidates = [
        item for item in all_results
        if item.get("squeeze_radar") and item["squeeze_radar"].get("score", 0.0) >= TELEGRAM_ALERT_MIN_SCORE
    ]
    candidates.sort(key=lambda x: x["squeeze_radar"]["score"], reverse=True)
    targets = []
    for item in candidates:
        market = item["market"]
        stage = item["squeeze_radar"]["stage"]
        prev = history.get(market)
        if prev is None:
            targets.append(item)
        else:
            elapsed = now_ts - prev.get("ts", 0.0)
            upgraded = (prev.get("stage") == "PRE_BREAKOUT" and stage == "IGNITION")
            if upgraded or elapsed >= cooldown_sec:
                targets.append(item)
    return targets


def evaluate_orderbook_radar(
    market: str,
    ob_signal: Optional[dict],
    trade_activity: Optional[dict] = None
) -> Optional[dict]:
    """
    총 매수/매도 호가창 총량 급변(매수벽 급증/매도벽 소화) 또는
    현재가 ±0.7% 주위로 호가 물량이 급격히 모이는 현상을 감지합니다.
    """
    if not ob_signal or ob_signal.get("status") != "ok":
        return None
    if trade_activity and trade_activity.get("trade_count_10m", 0) < 10:
        return None

    bid_chg = ob_signal.get("bid_change_pct", 0.0)
    ask_chg = ob_signal.get("ask_change_pct", 0.0)
    near_ratio = ob_signal.get("near_total_ratio", 0.0)
    near_diff = ob_signal.get("near_diff_pctp", 0.0)
    ba_ratio = ob_signal.get("bid_ask_ratio", 1.0)
    total_bid = ob_signal.get("total_bid_krw", 0.0)

    is_bid_surge = (bid_chg >= 120.0 and total_bid >= 20_000_000 and ba_ratio >= 1.2)
    is_ask_drain = (ask_chg <= -45.0 and ba_ratio >= 1.3)
    is_near_cluster = (near_ratio >= 45.0 and near_diff >= 15.0)

    if not (is_bid_surge or is_ask_drain or is_near_cluster):
        return None

    labels = []
    reasons = []
    if is_bid_surge:
        labels.append("매수벽 급증")
        reasons.append(f"매수총량 {bid_chg:+.0f}%")
    if is_ask_drain:
        labels.append("매도벽 소화")
        reasons.append(f"매도총량 {ask_chg:+.0f}%")
    if is_near_cluster:
        labels.append("근접 호가 밀집")
        reasons.append(f"근접호가 {near_ratio:.1f}%({near_diff:+.1f}%p)")

    reasons.append(f"매수/매도비 {ba_ratio:.2f}")
    score = (
        max(0.0, bid_chg / 20.0)
        + max(0.0, near_diff * 0.8)
        + (10.0 if is_ask_drain else 0.0)
    )

    return {
        "market": market,
        "label": "+".join(labels),
        "bid_change_pct": bid_chg,
        "ask_change_pct": ask_chg,
        "near_total_ratio": near_ratio,
        "near_diff_pctp": near_diff,
        "bid_ask_ratio": ba_ratio,
        "total_bid_krw": total_bid,
        "score": round(score, 1),
        "reason": " · ".join(reasons)
    }


def _filter_volume_targets(
    all_results: list,
    history: dict,
    cooldown_sec: int,
    now_ts: float,
    radar_key: str = "volume_radar"
) -> list:
    candidates = [item for item in all_results if item.get(radar_key)]
    candidates.sort(key=lambda x: x[radar_key]["score"], reverse=True)
    targets = []
    for item in candidates:
        market = item["market"]
        if now_ts - history.get(market, 0.0) >= cooldown_sec:
            targets.append(item)
    return targets


def _fmt_price_krw(price: float) -> str:
    if price >= 100:
        return f"{price:,.0f}"
    if price >= 1:
        return f"{price:,.2f}"
    return f"{price:,.4f}"


def format_combined_telegram_message(
    sq_targets: list,
    vol_targets: list,
    btc_regime: dict,
    now_str: str,
    ob_targets: Optional[list] = None
) -> str:
    """
    텔레그램 스팸 필터 회피를 위해 외부 URL을 완전히 제거하고,
    스퀴즈 + 거래량 폭증 + 호가창 이상 종목을 각 최대 5개씩 1통으로 요약 포맷팅합니다.
    """
    ob_targets = ob_targets or []
    btc_safe = btc_regime.get("is_safe", True)
    btc_icon = "🟢 양호" if btc_safe else "🔴 위험/약세"
    btc_pb = btc_regime.get("btc_4h_pct_b", "-")
    lines = [
        f"📡 <b>[mtPond 레이더 요약]</b>",
        f"📊 BTC: {btc_icon} (4H %B {btc_pb}%) | {now_str}"
    ]

    if sq_targets:
        lines.append(f"\n⚡ <b>스퀴즈 폭발 임박 ({len(sq_targets)}종목)</b>")
        for idx, item in enumerate(sq_targets[:5], start=1):
            sq = item["squeeze_radar"]
            icon = "🚀" if sq["stage"] == "IGNITION" else "⏳"
            p_str = _fmt_price_krw(item.get("price", 0.0))
            lines.append(
                f"{idx}. <b>{item['market']}</b> [{icon} {sq['stage_label']}] "
                f"{p_str}원 ({sq.get('change_24h_pct', 0.0):+.1f}%)\n"
                f"   └ {sq['reason']}"
            )
        if len(sq_targets) > 5:
            lines.append(f"   ... 외 {len(sq_targets) - 5}종목")

    if vol_targets:
        lines.append(f"\n🚀 <b>거래량 폭증 ({len(vol_targets)}종목)</b>")
        for idx, item in enumerate(vol_targets[:5], start=1):
            vr = item["volume_radar"]
            p_str = _fmt_price_krw(item.get("price", 0.0))
            lines.append(
                f"{idx}. <b>{item['market']}</b> [{vr['trigger_tf']}] "
                f"{p_str}원 ({vr.get('change_24h_pct', 0.0):+.1f}%)\n"
                f"   └ {vr['reason']}"
            )
        if len(vol_targets) > 5:
            lines.append(f"   ... 외 {len(vol_targets) - 5}종목")

    if ob_targets:
        lines.append(f"\n🧱 <b>호가창 이상 감지 ({len(ob_targets)}종목)</b>")
        for idx, item in enumerate(ob_targets[:5], start=1):
            ob = item["orderbook_radar"]
            p_str = _fmt_price_krw(item.get("price", 0.0))
            lines.append(
                f"{idx}. <b>{item['market']}</b> [{ob['label']}] {p_str}원\n"
                f"   └ {ob['reason']}"
            )
        if len(ob_targets) > 5:
            lines.append(f"   ... 외 {len(ob_targets) - 5}종목")

    return "\n".join(lines)


async def notify_telegram_combined_alerts(
    client: httpx.AsyncClient,
    all_results: list,
    btc_regime: dict,
    now_str: str
):
    """스퀴즈 + 거래량 폭증 + 호가 이상 알림을 글로벌 쿨다운 체크 후 1통으로 통합 발송합니다."""
    global _telegram_last_sent_ts
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    now_ts = time.time()
    if now_ts - _telegram_last_sent_ts < TELEGRAM_GLOBAL_COOLDOWN_SEC:
        return

    sq_targets = _filter_squeeze_targets(all_results, _squeeze_alert_history, TELEGRAM_SQUEEZE_COOLDOWN_SEC, now_ts)
    vol_targets = _filter_volume_targets(all_results, _vol_alert_history, TELEGRAM_VOL_COOLDOWN_SEC, now_ts, "volume_radar")
    ob_targets = _filter_volume_targets(all_results, _ob_alert_history, TELEGRAM_OB_COOLDOWN_SEC, now_ts, "orderbook_radar")

    if not sq_targets and not vol_targets and not ob_targets:
        return

    msg = format_combined_telegram_message(sq_targets, vol_targets, btc_regime, now_str, ob_targets=ob_targets)
    ok = await send_telegram_message(client, msg)
    if ok:
        _telegram_last_sent_ts = now_ts
        for item in sq_targets:
            _squeeze_alert_history[item["market"]] = {
                "ts": now_ts,
                "stage": item["squeeze_radar"]["stage"],
            }
        for item in vol_targets:
            _vol_alert_history[item["market"]] = now_ts
        for item in ob_targets:
            _ob_alert_history[item["market"]] = now_ts
        print(f"📨 [TELEGRAM] 통합 레이더 발송 완료 (스퀴즈 {len(sq_targets)}개, 거래량 {len(vol_targets)}개, 호가 {len(ob_targets)}개)")


async def send_discord_webhook(client: httpx.AsyncClient, payload: dict) -> bool:
    """설정된 디스코드 웹훅(콤마 구분 다중 지원)으로 메시지를 발송합니다."""
    if not DISCORD_WEBHOOK_URL:
        return False

    urls = [u.strip() for u in DISCORD_WEBHOOK_URL.split(",") if u.strip()]
    if not urls:
        return False

    all_ok = True
    for url in urls:
        try:
            resp = await client.post(url, json=payload, timeout=8.0)
            if resp.status_code not in (200, 204):
                print(f"[DISCORD][WARN] 발송 실패(status={resp.status_code}): {resp.text[:200]}")
                all_ok = False
        except Exception as e:
            print(f"[DISCORD][ERR] 발송 오류: {e}")
            all_ok = False
    return all_ok


def build_discord_alert_payload(
    sq_targets: list,
    vol_targets: list,
    btc_regime: dict,
    now_str: str,
    ob_targets: Optional[list] = None
) -> dict:
    """스퀴즈/거래량 폭증/호가창 이상 포착 결과를 Discord Embed 페이로드로 생성합니다."""
    ob_targets = ob_targets or []
    btc_safe = btc_regime.get("is_safe", True)
    btc_icon = "🟢 양호" if btc_safe else "🔴 위험/약세"
    btc_pb = btc_regime.get("btc_4h_pct_b", "-")
    embeds = []

    if sq_targets:
        sq_lines = []
        for idx, item in enumerate(sq_targets[:10], start=1):
            mkt = item["market"]
            sq = item["squeeze_radar"]
            icon = "🚀" if sq["stage"] == "IGNITION" else "⏳"
            p_str = _fmt_price_krw(item.get("price", 0.0))
            url = f"https://upbit.com/exchange?code=CRIX.UPBIT.{mkt}"
            sq_lines.append(
                f"**{idx}. [{mkt}]({url})** [{icon} {sq['stage_label']}] (점수 **{sq['score']}**)\n"
                f"• 현재가: {p_str}원 (24H {sq.get('change_24h_pct', 0.0):+.2f}%)\n"
                f"• {sq['reason']}"
            )
        if len(sq_targets) > 10:
            sq_lines.append(f"... 외 {len(sq_targets) - 10}종목")
        embeds.append({
            "title": f"⚡ 스퀴즈 폭발 임박 레이더 ({len(sq_targets)}종목)",
            "description": "\n\n".join(sq_lines)[:4000],
            "color": 0x8B5CF6,
            "footer": {"text": f"BTC: {btc_icon} (4H %B {btc_pb}%) · {now_str}"}
        })

    if vol_targets:
        vol_lines = []
        for idx, item in enumerate(vol_targets[:10], start=1):
            mkt = item["market"]
            vr = item["volume_radar"]
            p_str = _fmt_price_krw(item.get("price", 0.0))
            url = f"https://upbit.com/exchange?code=CRIX.UPBIT.{mkt}"
            vol_lines.append(
                f"**{idx}. [{mkt}]({url})** [{vr['trigger_tf']}] (점수 **{vr['score']}**)\n"
                f"• 현재가: {p_str}원 (24H {vr.get('change_24h_pct', 0.0):+.2f}%)\n"
                f"• {vr['reason']}"
            )
        if len(vol_targets) > 10:
            vol_lines.append(f"... 외 {len(vol_targets) - 10}종목")
        embeds.append({
            "title": f"🚀 거래량 폭증 레이더 ({len(vol_targets)}종목)",
            "description": "\n\n".join(vol_lines)[:4000],
            "color": 0x10B981,
            "footer": {"text": f"BTC: {btc_icon} (4H %B {btc_pb}%) · {now_str}"}
        })

    if ob_targets:
        ob_lines = []
        for idx, item in enumerate(ob_targets[:10], start=1):
            mkt = item["market"]
            ob = item["orderbook_radar"]
            p_str = _fmt_price_krw(item.get("price", 0.0))
            url = f"https://upbit.com/exchange?code=CRIX.UPBIT.{mkt}"
            ob_lines.append(
                f"**{idx}. [{mkt}]({url})** [{ob['label']}] (점수 **{ob['score']}**)\n"
                f"• 현재가: {p_str}원\n"
                f"• {ob['reason']}"
            )
        if len(ob_targets) > 10:
            ob_lines.append(f"... 외 {len(ob_targets) - 10}종목")
        embeds.append({
            "title": f"🧱 호가창 이상 감지 레이더 ({len(ob_targets)}종목)",
            "description": "\n\n".join(ob_lines)[:4000],
            "color": 0x06B6D4,
            "footer": {"text": f"BTC: {btc_icon} (4H %B {btc_pb}%) · {now_str}"}
        })

    return {
        "username": "mtPond 레이더",
        "embeds": embeds[:10]
    }


async def notify_discord_alerts(
    client: httpx.AsyncClient,
    all_results: list,
    btc_regime: dict,
    now_str: str
):
    """디스코드 웹훅으로 스퀴즈/거래량 폭증/호가창 이상 알림을 발송합니다."""
    if not DISCORD_WEBHOOK_URL:
        return

    now_ts = time.time()
    sq_targets = _filter_squeeze_targets(all_results, _discord_squeeze_history, DISCORD_SQUEEZE_COOLDOWN_SEC, now_ts)
    vol_targets = _filter_volume_targets(all_results, _discord_vol_history, DISCORD_VOL_COOLDOWN_SEC, now_ts, "volume_radar")
    ob_targets = _filter_volume_targets(all_results, _discord_ob_history, DISCORD_OB_COOLDOWN_SEC, now_ts, "orderbook_radar")

    if not sq_targets and not vol_targets and not ob_targets:
        return

    payload = build_discord_alert_payload(sq_targets, vol_targets, btc_regime, now_str, ob_targets=ob_targets)
    ok = await send_discord_webhook(client, payload)
    if ok:
        for item in sq_targets:
            _discord_squeeze_history[item["market"]] = {
                "ts": now_ts,
                "stage": item["squeeze_radar"]["stage"],
            }
        for item in vol_targets:
            _discord_vol_history[item["market"]] = now_ts
        for item in ob_targets:
            _discord_ob_history[item["market"]] = now_ts
        print(f"📨 [DISCORD] 레이더 발송 완료 (스퀴즈 {len(sq_targets)}개, 거래량 {len(vol_targets)}개, 호가 {len(ob_targets)}개)")


def evaluate_volume_spike_radar(
    market: str,
    tf_results: dict,
    trade_activity: Optional[dict] = None,
    order_flow: Optional[dict] = None
) -> Optional[dict]:
    """
    스퀴즈 여부와 무관하게 10분봉/30분봉 거래량이 평균 대비 300% 이상 폭증하거나
    5분 실시간 매수 체결대금이 3배 이상 급증하는 상방 수급 유입 코인을 탐지합니다.
    """
    m10 = tf_results.get("10m")
    m30 = tf_results.get("30m")
    h1 = tf_results.get("1h")
    if not (m10 or m30):
        return None

    # 유령 호가 코인 노이즈 방지
    if trade_activity and trade_activity.get("trade_count_10m", 0) < 15:
        return None

    vol_10m = m10.get("volume_ratio", 0.0) if m10 else 0.0
    vol_30m = m30.get("volume_ratio", 0.0) if m30 else 0.0
    max_vol_pct = max(vol_10m, vol_30m)

    buy_ratio = order_flow.get("buy_volume_ratio") if order_flow else None
    buy_spike_3x = bool(buy_ratio is not None and buy_ratio >= 3.0)

    # 1. 거래량 폭증 조건 (캔들 300% 이상 또는 5분 매수 체결 3배 이상)
    if not (max_vol_pct >= 300.0 or buy_spike_3x):
        return None

    # 2. 음봉 폭락 / 매도 폭탄 제외
    if order_flow and order_flow.get("sell_spike") and (order_flow.get("down_score") or 0) >= 60.0:
        return None

    if vol_10m >= vol_30m and m10:
        trigger_tf = "10m"
        trigger_data = m10
    elif m30:
        trigger_tf = "30m"
        trigger_data = m30
    else:
        trigger_tf = "10m"
        trigger_data = m10

    is_bull_candle = bool(trigger_data and trigger_data.get("price", 0) >= trigger_data.get("open", 0))
    if not (is_bull_candle or buy_spike_3x):
        return None

    chg_24h = h1.get("change_24b_pct", 0.0) if h1 else (m30.get("change_24b_pct", 0.0) if m30 else 0.0)
    score = (max_vol_pct / 100.0) + ((buy_ratio * 2.0) if buy_ratio else 0.0)

    reason_parts = []
    if max_vol_pct >= 300.0:
        reason_parts.append(f"{trigger_tf} 거래량 {max_vol_pct:.0f}%")
    if buy_spike_3x:
        reason_parts.append(f"5m 매수 체결 {buy_ratio:.1f}배")

    return {
        "market": market,
        "trigger_tf": trigger_tf if max_vol_pct >= 300.0 else "5m(체결)",
        "vol_10m_pct": round(vol_10m, 1),
        "vol_30m_pct": round(vol_30m, 1),
        "max_vol_pct": round(max_vol_pct, 1),
        "buy_ratio_5m": buy_ratio,
        "change_24h_pct": chg_24h,
        "score": round(score, 1),
        "reason": " · ".join(reason_parts)
    }

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        return out

    if len(out) >= BB_PERIOD:
        out["MA"] = out["close"].rolling(BB_PERIOD).mean()
        out["STD"] = out["close"].rolling(BB_PERIOD).std(ddof=0)
        out["Upper"] = out["MA"] + BB_K * out["STD"]
        out["Lower"] = out["MA"] - BB_K * out["STD"]
        denom = BB_K * out["STD"]
        out["BB_Pos"] = (out["close"] - out["MA"]) / denom * 100
        out.loc[(denom == 0) | denom.isna(), "BB_Pos"] = 0.0
        bw_denom = out["MA"]
        out["BandWidth"] = (out["Upper"] - out["Lower"]) / bw_denom * 100
        out.loc[(bw_denom == 0) | bw_denom.isna(), "BandWidth"] = 0.0
    else:
        out["MA"] = np.nan
        out["STD"] = np.nan
        out["Upper"] = np.nan
        out["Lower"] = np.nan
        out["BB_Pos"] = 0.0
        out["BandWidth"] = 0.0

    out["HH20"] = out["high"].rolling(HHLL_PERIOD).max()
    out["LL20"] = out["low"].rolling(HHLL_PERIOD).min()
    span = out["HH20"] - out["LL20"]
    out["Range_Pos20"] = (out["close"] - out["LL20"]) / span * 100
    out.loc[(span == 0) | span.isna(), "Range_Pos20"] = 0.0

    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss
    out["RSI"] = 100 - (100 / (1 + rs))
    out.loc[avg_loss == 0, "RSI"] = 100
    out.loc[(avg_gain == 0) & (avg_loss > 0), "RSI"] = 0

    prev_close = out["close"].shift(1)
    tr_components = pd.concat([
        (out["high"] - out["low"]),
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs()
    ], axis=1)
    tr = tr_components.max(axis=1)
    out["ATR"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    ema_fast = out["close"].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = out["close"].ewm(span=MACD_SLOW, adjust=False).mean()
    out["MACD"] = ema_fast - ema_slow
    out["MACD_Signal"] = out["MACD"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    out = _add_trend10_for_collector(out, window=10)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)

    core_numeric_cols = [
        "close", "BB_Pos", "BandWidth", "Range_Pos20",
        "RSI", "ATR", "MACD", "MACD_Signal", "MACD_Hist"
    ]
    core_non_numeric_cols = ["Trend10"]
    exist_num = [c for c in core_numeric_cols if c in out.columns]
    if exist_num:
        for c in exist_num:
            out[c] = pd.to_numeric(out[c], errors='coerce')
        out[exist_num] = out[exist_num].fillna(0.0)

    for c in core_non_numeric_cols:
        if c in out.columns:
            out[c] = out[c].where(out[c].notna(), None)
    return out

def _add_trend10_for_collector(df: pd.DataFrame, window: int = 10, doji_char: str = "-") -> pd.DataFrame:
    out = df.copy()
    if not {"open", "close"}.issubset(out.columns):
        out["Trend10"] = None
        return out
    out["_mid"] = (out["open"] + out["close"]) / 2.0
    patterns = [None] * len(out)
    for i in range(window - 1, len(out)):
        win = out.iloc[i - window + 1: i + 1]
        avg_mid = win["_mid"].mean()
        chars = []
        for _, row in win.iterrows():
            o = row["open"]; c = row["close"]
            m = (o + c) / 2.0
            high_flag = m >= avg_mid
            if c > o:
                chars.append("U" if high_flag else "u")
            elif c < o:
                chars.append("D" if high_flag else "d")
            else:
                chars.append(doji_char)
        patterns[i] = "".join(chars)
    out["Trend10"] = patterns
    out.drop(columns=["_mid"], inplace=True, errors="ignore")
    return out

def _sanitize_value(v, use_null=False):
    if isinstance(v, (float, int)):
        if math.isnan(v) or math.isinf(v):
            return None if use_null else 0.0
        return float(v)
    return v

def _sanitize_record(d: dict, use_null=False):
    for k, v in d.items():
        if isinstance(v, (float, int)):
            if math.isnan(v) or math.isinf(v):
                d[k] = None if use_null else 0.0
    return d

async def collect_bb_for_timeframe(client: httpx.AsyncClient, markets: list, unit: int, sem: asyncio.Semaphore):
    results = []
    for market in markets:
        async with sem:
            try:
                df = await fetch_candles_async(client, market, unit, BB_CANDLE_COUNT)
            except Exception:
                await asyncio.sleep(0.1)
                continue
        if df.empty:
            continue
        df_ind = compute_indicators(df)
        last = df_ind.iloc[-1]
        record = {
            "market": market,
            "close": _sanitize_value(last.get("close")),
            "BB_Pos": _sanitize_value(last.get("BB_Pos")),
            "BandWidth": _sanitize_value(last.get("BandWidth")),
            "Range_Pos20": _sanitize_value(last.get("Range_Pos20")),
            "RSI": _sanitize_value(last.get("RSI")),
            "ATR": _sanitize_value(last.get("ATR")),
            "MACD": _sanitize_value(last.get("MACD")),
            "MACD_Signal": _sanitize_value(last.get("MACD_Signal")),
            "MACD_Hist": _sanitize_value(last.get("MACD_Hist")),
            "Trend10": last.get("Trend10", None),
            "volume": _sanitize_value(last.get("volume", None)),
            "time": last.name.isoformat()
        }
        record = _sanitize_record(record)
        results.append(record)
        await asyncio.sleep(0.02)
    results.sort(key=lambda x: x["BB_Pos"], reverse=True)
    return results

async def _run_bb_collection_once():
    global bbtrend_cache, _EMPTY_STREAK

    markets = await fetch_top30_from_api()
    if not markets:
        _EMPTY_STREAK += 1
        if _EMPTY_STREAK >= _EMPTY_FALLBACK_THRESHOLD:
            markets = krw_markets[:30]
        else:
            bbtrend_cache.update({
                "updated": datetime.now(timezone.utc).isoformat(),
                "timeframes": {},
                "markets_used": [],
                "status": "empty"
            })
            return
    else:
        _EMPTY_STREAK = 0

    sem = asyncio.Semaphore(BB_SEMAPHORE_LIMIT)
    async with httpx.AsyncClient(timeout=10) as client:
        tf_results = {}
        for unit in BB_TIMEFRAMES:
            data = await collect_bb_for_timeframe(client, markets, unit, sem)
            tf_results[f"{unit}m"] = data

    status_flag = "ok" if any(tf_results.values()) else "empty"
    bbtrend_cache.update({
        "updated": datetime.now(timezone.utc).isoformat(),
        "timeframes": tf_results,
        "markets_used": markets,
        "status": status_flag
    })

async def bb_collector_loop():
    await asyncio.sleep(5)
    while True:
        try:
            await _run_bb_collection_once()
        except Exception as e:
            print(f"[bb_collector_loop] error: {e}")
        await asyncio.sleep(BB_LOOP_INTERVAL)

def start_bb_collector_once():
    global _bb_collector_started
    if not _bb_collector_started:
        asyncio.create_task(bb_collector_loop())
        _bb_collector_started = True

# ===============================================================================================
# VWMA 크로스 관련 (trend_loop)
# ===============================================================================================
async def get_trendcoins() -> List[str]:
    # 내부 인메모리 데이터를 직접 조회하여 순환 네트워크 호출(self-call) 제거
    coins = get_top30_markets_internal(fallback_to_krw=True)
    return coins

RL_RE = re.compile(r"group=(\w+); *min=(\d+); *sec=(\d+)")

def parse_remaining_req(header_value: str):
    if not header_value:
        return None
    m = RL_RE.search(header_value)
    if not m:
        return None
    group, min_cnt, sec_cnt = m.groups()
    return {"group": group, "min": int(min_cnt), "sec": int(sec_cnt)}

async def polite_get_async(client: httpx.AsyncClient, url: str, max_retry: int = 8, base_sleep: float = 0.12, jitter: float = 0.05):
    for attempt in range(1, max_retry + 1):
        resp = await client.get(url, timeout=10.0)
        rem_header = resp.headers.get("Remaining-Req")
        rem = parse_remaining_req(rem_header)

        if resp.status_code == 200:
            if rem and rem["sec"] <= 1:
                await asyncio.sleep(0.25 + random.uniform(0, 0.05))
            return resp

        if resp.status_code == 429:
            ra = resp.headers.get("Retry-After")
            wait = float(ra) if ra else min(2.0, base_sleep * (2 ** (attempt - 1)) + random.uniform(0, jitter))
            if rem and rem["sec"] == 0:
                wait = max(wait, 0.6)
            print(f"[WARN] 429 too_many_requests attempt={attempt} waiting {wait:.3f}s rem={rem}")
            await asyncio.sleep(wait)
            continue

        resp.raise_for_status()

    raise RuntimeError("429 재시도 초과")

def polite_get(url, max_retry=8, base_sleep=0.12, jitter=0.05):
    for attempt in range(1, max_retry+1):
        resp = requests.get(url)
        rem_header = resp.headers.get("Remaining-Req")
        rem = parse_remaining_req(rem_header)

        if resp.status_code == 200:
            if rem and rem["sec"] <= 1:
                time.sleep(0.25 + random.uniform(0, 0.05))
            return resp

        if resp.status_code == 429:
            ra = resp.headers.get("Retry-After")
            wait = float(ra) if ra else min(2.0, base_sleep * (2 ** (attempt - 1)) + random.uniform(0, jitter))
            if rem and rem["sec"] == 0:
                wait = max(wait, 0.6)
            print(f"[WARN] 429 too_many_requests attempt={attempt} waiting {wait:.3f}s rem={rem}")
            time.sleep(wait)
            continue

        resp.raise_for_status()

    raise RuntimeError("429 재시도 초과")

async def peak_trade(ticker='KRW-BTC', short_window=3, long_window=20, count=180, candle_unit='1h', client: Optional[httpx.AsyncClient] = None):
    candle_map = {
        '1d': ('days', ''),
        '4h': ('minutes', 240),
        '1h': ('minutes', 60),
        '30m': ('minutes', 30),
        '15m': ('minutes', 15),
        '10m': ('minutes', 10),
        '5m': ('minutes', 5),
        '3m': ('minutes', 3),
        '1m': ('minutes', 1),
    }
    if candle_unit not in candle_map:
        raise ValueError(f"지원하지 않는 단위: {candle_unit}")
    api_type, minute = candle_map[candle_unit]

    url = f'https://api.upbit.com/v1/candles/days?market={ticker}&count={count}' if api_type == 'days' else f'https://api.upbit.com/v1/candles/minutes/{minute}?market={ticker}&count={count}'
    if client is not None:
        resp = await polite_get_async(client, url)
    else:
        async with httpx.AsyncClient(timeout=10.0) as local_client:
            resp = await polite_get_async(local_client, url)
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError(f"JSON 파싱 실패 status={resp.status_code} text={resp.text[:200]}")

    if isinstance(data, dict) and 'error' in data:
        raise RuntimeError(f"Upbit API 오류: {data['error']}")
    if not isinstance(data, list) or len(data) == 0:
        cross_memory[ticker] = {'error': '빈 데이터', 'ticker': ticker}
        return

    df = pd.DataFrame(data)
    idx = pd.to_datetime(df['candle_date_time_utc'], format='%Y-%m-%dT%H:%M:%S', utc=True).dt.tz_convert('Asia/Seoul')
    df.index = idx
    df.index.name = 'candle_time_kst'
    df = df.sort_index()

    need_len = max(short_window, long_window)
    if len(df) < need_len:
        cross_memory[ticker] = {'error': '데이터 길이 부족', 'len': len(df), 'need': need_len}
        return

    sw_col, lw_col = f'VWMA_{short_window}', f'VWMA_{long_window}'
    df[sw_col] = (df['trade_price'] * df['candle_acc_trade_volume']).rolling(window=short_window).sum() / df['candle_acc_trade_volume'].rolling(window=short_window).sum()
    df[lw_col] = (df['trade_price'] * df['candle_acc_trade_volume']).rolling(window=long_window).sum() / df['candle_acc_trade_volume'].rolling(window=long_window).sum()
    df['vwma_diff'] = df[sw_col] - df[lw_col]

    valid = df.dropna(subset=['vwma_diff'])
    if valid.empty:
        cross_memory[ticker] = {'error': 'VWMA NaN 지속', 'ticker': ticker}
        return

    golden = valid[(valid['vwma_diff'].shift(1) < 0) & (valid['vwma_diff'] > 0)].copy()
    golden['cross_type'] = 'golden'
    dead = valid[(valid['vwma_diff'].shift(1) > 0) & (valid['vwma_diff'] < 0)].copy()
    dead['cross_type'] = 'dead'

    crosses = pd.concat([golden, dead]).sort_index()
    last_2 = crosses.tail(2)
    now = pd.Timestamp.now(tz='Asia/Seoul')

    if last_2.empty:
        cross_memory[ticker] = {'last_2_crosses': [], 'latest_cross_type': None, 'note': '교차 없음', 'updated': now}
        return

    latest_cross_time = last_2.index[-1]
    elapsed = now - latest_cross_time

    if len(df) >= 6 and not df[sw_col].iloc[-2:].isna().any():
        sw_dir = 'UP' if df[sw_col].iloc[-1] > df[sw_col].iloc[-2] else 'DN'
        lw_dir = 'UP' if df[lw_col].iloc[-1] > df[lw_col].iloc[-2] else 'DN'
        sw_slope = df[sw_col].iloc[-1] - df[sw_col].iloc[-2]
        lw_now = df[lw_col].iloc[-1]
        lw_mean6 = df[lw_col].iloc[-6:].mean()
        lw_slope = lw_now - lw_mean6
        sw_angle = np.degrees(np.arctan(sw_slope))
        lw_angle = np.degrees(np.arctan(lw_slope))
        vol_slope = df['candle_acc_trade_volume'].iloc[-1] - df['candle_acc_trade_volume'].iloc[-2]
        vol_angle = np.degrees(np.arctan(vol_slope))
    else:
        sw_dir = lw_dir = 'N/A'
        sw_angle = lw_angle = vol_angle = None

    cross_memory[ticker] = {
        'last_2_crosses': [{'type': r['cross_type'], 'time': t} for t, r in last_2.iterrows()],
        'latest_cross_type': last_2.iloc[-1]['cross_type'],
        'latest_cross_time': latest_cross_time,
        'now': now,
        'elapsed': elapsed,
        sw_col: df[sw_col].iloc[-1],
        lw_col: df[lw_col].iloc[-1],
        f'{sw_col}_dir': sw_dir,
        f'{lw_col}_dir': lw_dir,
        f'{sw_col}_angle': sw_angle,
        f'{lw_col}_angle': lw_angle,
        'volume': df['candle_acc_trade_volume'].iloc[-1],
        'volume_angle': vol_angle
    }

async def trend_loop():
    async with httpx.AsyncClient() as client:
        while True:
            coins = await get_trendcoins()
            if not coins:
                await asyncio.sleep(5)
                continue
            for coin in coins:
                try:
                    await peak_trade(ticker=coin, candle_unit='1m', client=client)
                except Exception as e:
                    print(f"peak_trade 실패({coin}): {e}")
                await asyncio.sleep(0.5)
            await asyncio.sleep(15)

async def get_current_prices():
    server_url = "https://api.upbit.com"
    params = {"quote_currencies": "KRW"}
    async with httpx.AsyncClient(timeout=5.0) as client:
        res = await client.get(server_url + "/v1/ticker/all", params=params)
        data = res.json()
        result = []
        for item in data:
            market = item.get("market")
            trade_price = item.get("trade_price")
            if market and trade_price:
                result.append({"market": market, "trade_price": trade_price})
        return result

# ===============================================================================================
# 패턴 분석 전역 캐시 & 체결 건수 함수
# ===============================================================================================
BB_ANALYSIS_TIMEFRAMES = [
    {"key": "10m", "type": "minutes", "unit": 10},
    {"key": "30m", "type": "minutes", "unit": 30},
    {"key": "1h", "type": "minutes", "unit": 60},
    {"key": "4h", "type": "minutes", "unit": 240},
    {"key": "1d", "type": "days", "unit": None},
]

BB_PATTERN_INTERVAL = 600
BB_ANALYSIS_SEMAPHORE_LIMIT = 5

bb_pattern_cache = {
    "updated": None,
    "status": "initial",
    "total_markets": 0,
    "data": []
}
_bb_pattern_lock = asyncio.Lock()
_bb_pattern_collector_started = False

async def fetch_pattern_candles_async(client: httpx.AsyncClient, market: str, candle_type: str, count: int = 60, unit: int = None) -> pd.DataFrame:
    base_url = "https://api.upbit.com/v1/candles"
    url = f"{base_url}/days" if candle_type == "days" else f"{base_url}/minutes/{unit}"
    params = {"market": market, "count": count}

    try:
        r = await client.get(url, params=params, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if not data:
                return pd.DataFrame()
            df = pd.DataFrame(data).iloc[::-1].reset_index(drop=True)
            num_cols = ['opening_price', 'high_price', 'low_price', 'trade_price', 'candle_acc_trade_volume']
            df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce')
            return df
    except Exception:
        pass
    return pd.DataFrame()

async def get_trade_activity(market: str, client: httpx.AsyncClient):
    """
    최근 500개 체결 틱을 기준으로:
    1) 직전 10분 체결 건수
    2) 직전 1시간 체결 건수
    3) 마지막 체결 경과 시간(초)
    """
    url = f"https://api.upbit.com/v1/trades/ticks?market={market}&count=500"
    try:
        res = await client.get(url, timeout=5.0)
        if res.status_code != 200:
            return {"trade_count_10m": 0, "trade_count_1h": 0, "last_trade_sec": 9999, "activity_level": "cold"}

        ticks = res.json()
        if not ticks:
            return {"trade_count_10m": 0, "trade_count_1h": 0, "last_trade_sec": 9999, "activity_level": "cold"}

        now_utc = datetime.now(timezone.utc)
        ten_min_ago = now_utc - timedelta(minutes=10)
        one_hour_ago = now_utc - timedelta(hours=1)

        c_10m = 0
        c_1h = 0

        for t in ticks:
            dt_str = f"{t['trade_date_utc']} {t['trade_time_utc']}"
            t_dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            if t_dt >= ten_min_ago:
                c_10m += 1
            if t_dt >= one_hour_ago:
                c_1h += 1

        latest_str = f"{ticks[0]['trade_date_utc']} {ticks[0]['trade_time_utc']}"
        latest_dt = datetime.strptime(latest_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        last_trade_sec = int((now_utc - latest_dt).total_seconds())

        if c_10m >= 60:
            activity_level = "hot"
        elif c_10m >= 10:
            activity_level = "normal"
        else:
            activity_level = "cold"

        return {
            "trade_count_10m": c_10m,
            "trade_count_1h": c_1h,
            "last_trade_sec": last_trade_sec,
            "activity_level": activity_level
        }
    except Exception:
        return {"trade_count_10m": 0, "trade_count_1h": 0, "last_trade_sec": 9999, "activity_level": "cold"}

def analyze_tf_pattern(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0, rsi_period: int = 14, atr_period: int = 14) -> dict:
    if len(df) < max(bb_period, rsi_period, atr_period) + 10:
        return None

    close = df['trade_price']
    high = df['high_price']
    low = df['low_price']
    vol = df['candle_acc_trade_volume']

    ma = close.rolling(window=bb_period).mean()
    std = close.rolling(window=bb_period).std(ddof=0)
    upper = ma + (std * bb_std)
    lower = ma - (std * bb_std)

    band_denom = (upper - lower).replace(0, np.nan)
    pct_b = (close - lower) / band_denom
    band_width = (upper - lower) / ma.replace(0, np.nan)

    c_now, c_prev = close.iloc[-1], close.iloc[-2]
    o_now = df['opening_price'].iloc[-1]
    pb_now = pct_b.iloc[-1]
    pb_prev = pct_b.iloc[-2]
    ma_now, ma_prev = ma.iloc[-1], ma.iloc[-2]
    bw_now = band_width.iloc[-1]

    min_bw_20 = band_width.tail(20).min()
    is_squeeze = (bw_now <= (min_bw_20 * 1.15)) if pd.notna(min_bw_20) else False
    bw_expanding = (bw_now > band_width.iloc[-2]) if pd.notna(bw_now) else False

    vol_ma20 = vol.rolling(20).mean()
    curr_vol = vol.iloc[-1]
    prev_vol_avg = vol_ma20.iloc[-2]
    volume_ratio = (curr_vol / prev_vol_avg) if prev_vol_avg > 0 else 1.0
    is_volume_spike = bool(volume_ratio >= 2.0)

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    is_bearish_div = False
    if high.iloc[-1] >= high.tail(15).max() * 0.99:
        prev_rsi_peak = rsi.tail(15).iloc[:-2].max()
        if pd.notna(prev_rsi_peak) and (rsi.iloc[-1] < prev_rsi_peak - 3.0):
            is_bearish_div = True

    prev_close_s = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close_s).abs(),
        (low - prev_close_s).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()

    curr_close = close.iloc[-1]
    curr_upper = upper.iloc[-1]
    curr_atr = atr.iloc[-1] if pd.notna(atr.iloc[-1]) else 0.0

    expected_profit = max(0.0, curr_upper - curr_close)
    expected_risk = max(curr_close * 0.005, curr_atr * 1.5)
    rr_ratio = expected_profit / expected_risk if expected_risk > 0 else 0.0

    pattern = "횡보 / 방향 탐색"
    bias = "중립"
    score = 0
    signal_status = "HOLD"
    reasons = []

    if pb_now >= 0.85 and pb_prev >= 0.85 and ma_now > ma_prev:
        pattern = "상승 밴드 라이딩"
        bias = "상승 지속"
        score = 2
    elif is_squeeze and bw_expanding and (pb_now > 0.8 and pb_prev <= 0.8):
        pattern = "스퀴즈 후 상단 돌파"
        bias = "강력 상승 기대"
        score = 3
    elif pb_prev >= 1.0 and pb_now < 0.9 and (c_now < o_now):
        pattern = "상단 저항 피뢰침 이탈"
        bias = "단기 조정/하락 주의"
        score = -2
    elif pb_prev <= 0.1 and pb_now > 0.2 and (c_now > o_now):
        pattern = "하단 지지 양봉 반등"
        bias = "기술적 반등 기대"
        score = 2
    elif pb_prev < 0.5 and pb_now >= 0.5:
        pattern = "중심선 상향 돌파"
        bias = "상승 전환"
        score = 1
    elif pb_prev > 0.5 and pb_now <= 0.5:
        pattern = "중심선 하향 이탈"
        bias = "하락 전환"
        score = -1
    elif pb_now <= 0.15 and pb_prev <= 0.15 and ma_now < ma_prev:
        pattern = "하락 밴드 라이딩"
        bias = "하락 추세 지속"
        score = -3

    if is_squeeze and bw_expanding and (pb_now >= 0.8):
        if is_volume_spike and not is_bearish_div:
            signal_status = "STRONG_BUY"
            reasons.append("스퀴즈 탈출 + 거래량 폭증")
        elif not is_volume_spike:
            reasons.append("가짜 돌파 의심 (거래량 부족)")
    elif pb_prev < 0.5 and pb_now >= 0.5:
        if not is_bearish_div:
            if rr_ratio >= 1.5:
                signal_status = "BUY"
                reasons.append(f"중심선 돌파 (손익비 {rr_ratio:.2f})")
            else:
                reasons.append(f"손익비 미달 ({rr_ratio:.2f} < 1.5)")

    if is_bearish_div and pb_now >= 0.8:
        signal_status = "WARNING_SELL"
        reasons.append("RSI 약세 다이버전스 (고점 이탈 주의)")

    candle_ranges = high - low
    avg_volatility_pct = (candle_ranges / df['opening_price'] * 100).tail(14).mean()

    bw_valid = band_width.dropna()
    bw_pct = round(float(bw_now) * 100, 2) if pd.notna(bw_now) else 0.0
    bw_rank_pct = round(float((bw_valid <= bw_now).mean() * 100), 1) if len(bw_valid) > 0 and pd.notna(bw_now) else 50.0
    bw_thresh = max(float(bw_valid.quantile(0.35)), 0.08) if len(bw_valid) > 0 else 0.08
    squeeze_bars = 0
    for val in reversed(bw_valid.tolist()):
        if val <= bw_thresh:
            squeeze_bars += 1
        else:
            break
    change_24b_pct = ((c_now - close.iloc[-25]) / close.iloc[-25] * 100) if len(close) >= 25 and close.iloc[-25] > 0 else 0.0

    return {
        "price": curr_close,
        "high": float(high.iloc[-1]),
        "open": float(df['opening_price'].iloc[-1]),
        "low": float(low.iloc[-1]),
        "rsi": round(float(rsi.iloc[-1]), 1) if pd.notna(rsi.iloc[-1]) else 50.0,
        "pct_b": round(float(pb_now) * 100, 1) if pd.notna(pb_now) else 50.0,
        "bw_pct": bw_pct,
        "bw_rank_pct": bw_rank_pct,
        "squeeze_bars": int(squeeze_bars),
        "change_24b_pct": round(float(change_24b_pct), 2),
        "pattern": pattern,
        "bias": bias,
        "score": score,
        "bandwidth_expanding": bool(bw_expanding),
        "expected_volatility_pct": round(float(avg_volatility_pct), 2) if pd.notna(avg_volatility_pct) else 0.0,
        "volume_ratio": round(float(volume_ratio) * 100, 1),
        "is_vol_spike": is_volume_spike,
        "is_bearish_div": is_bearish_div,
        "atr": round(float(curr_atr), 2),
        "rr_ratio": round(float(rr_ratio), 2),
        "signal": signal_status,
        "reason": ", ".join(reasons) if reasons else "특이 패턴 없음"
    }

async def analyze_single_market(
    client: httpx.AsyncClient,
    market: str,
    sem: asyncio.Semaphore,
    btc_safe: bool = True
) -> dict:
    tf_data = {}
    total_score = 0
    current_price = 0.0

    for tf in BB_ANALYSIS_TIMEFRAMES:
        async with sem:
            df = await fetch_pattern_candles_async(
                client, market, candle_type=tf["type"], count=60, unit=tf["unit"]
            )
            await asyncio.sleep(0.08)

        if not df.empty:
            if current_price == 0.0:
                current_price = float(df['trade_price'].iloc[-1])
            res = analyze_tf_pattern(df)
            if res:
                tf_data[tf["key"]] = res
                weight = 2 if tf["key"] in ("1d", "4h") else 1
                total_score += res["score"] * weight

    if not tf_data:
        return None

    # [체결 활동도 & 오더 플로우 선행 집계]
    trade_activity = await get_trade_activity(market, client)
    order_flow = calculate_order_flow_signal(market)

    # [고승률 & 비트코인 레짐이 적용된 추천 평가]
    recommendation = evaluate_coin_recommendation(
        market,
        tf_data,
        trade_activity=trade_activity,
        order_flow=order_flow,
        btc_safe=btc_safe
    )

    # [선제 포착: 초고압 스퀴즈 폭발 임박 레이더]
    squeeze_radar = evaluate_squeeze_radar(
        market,
        tf_data,
        trade_activity=trade_activity,
        order_flow=order_flow
    )

    # [급등 수급 포착: 거래량 폭증 레이더]
    volume_radar = evaluate_volume_spike_radar(
        market,
        tf_data,
        trade_activity=trade_activity,
        order_flow=order_flow
    )

    # [호가창 이상 감지: 총량 급변 & 현재가 근접 밀집]
    ob_signal = calculate_orderbook_signal(market)
    orderbook_radar = evaluate_orderbook_radar(
        market,
        ob_signal,
        trade_activity=trade_activity
    )

    return {
        "market": market,
        "price": current_price,
        "overall_score": total_score,
        "trade_activity": trade_activity,
        "order_flow": order_flow,
        "orderbook_signal": ob_signal,
        "recommendation": recommendation,
        "squeeze_radar": squeeze_radar,
        "volume_radar": volume_radar,
        "orderbook_radar": orderbook_radar,
        "timeframes": tf_data
    }

async def run_market_pattern_collector_once():
    global bb_pattern_cache
    if not krw_markets:
        return

    sem = asyncio.Semaphore(BB_ANALYSIS_SEMAPHORE_LIMIT)
    all_results = []

    async with httpx.AsyncClient(timeout=10) as client:
        # [1. 비트코인(KRW-BTC) 마켓 레짐 진단]
        btc_regime = await check_btc_market_regime(client)
        btc_safe = btc_regime.get("is_safe", True)
        if not btc_safe:
            print(f"🚨 [MARKET-REGIME] 비트코인 약세/위험장 감지! ({btc_regime['reason']}) -> 알트코인 추천 0개 강제 셧다운(현금 100% 관망)")
        else:
            print(f"🟢 [MARKET-REGIME] 비트코인 시장 상태 양호 (4H %B: {btc_regime.get('btc_4h_pct_b')}%, RSI: {btc_regime.get('btc_4h_rsi')}) -> 정상 추천 가동")

        for market in krw_markets:
            try:
                res = await analyze_single_market(client, market, sem, btc_safe=btc_safe)
                if res:
                    all_results.append(res)
            except Exception as e:
                print(f"[bb_pattern] market {market} 분석 실패: {e}")

    all_results.sort(
        key=lambda x: (
            x["overall_score"],
            1 if x.get("recommendation") else 0,
            x["recommendation"]["priority_score"] if x.get("recommendation") else 0
        ),
        reverse=True
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    async with _bb_pattern_lock:
        bb_pattern_cache = {
            "updated": now_str,
            "status": "ok",
            "btc_regime": btc_regime,
            "total_markets": len(all_results),
            "recommended_count": len([x for x in all_results if x.get("recommendation")]),
            "squeeze_count": len([x for x in all_results if x.get("squeeze_radar")]),
            "vol_spike_count": len([x for x in all_results if x.get("volume_radar")]),
            "ob_radar_count": len([x for x in all_results if x.get("orderbook_radar")]),
            "data": all_results
        }
    print(f"[{datetime.now().strftime('%H:%M:%S')}] KRW {len(all_results)}개 코인 분석 완료 (추천 통과: {bb_pattern_cache['recommended_count']}개, 스퀴즈 임박: {bb_pattern_cache['squeeze_count']}개, 거래량 폭증: {bb_pattern_cache['vol_spike_count']}개, 호가 이상: {bb_pattern_cache['ob_radar_count']}개, BTC상태: {btc_regime.get('status')})")

    try:
        async with httpx.AsyncClient(timeout=10) as alert_client:
            await notify_telegram_combined_alerts(alert_client, all_results, btc_regime, now_str)
            await notify_discord_alerts(alert_client, all_results, btc_regime, now_str)
    except Exception as e:
        print(f"[ALERT][ERR] 텔레그램/디스코드 알림 처리 중 오류: {e}")

async def bb_pattern_collector_loop():
    await asyncio.sleep(5)
    try:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 초기 전체 코인 패턴 수집 시작")
        await run_market_pattern_collector_once()
    except Exception as e:
        print(f"[bb_pattern_collector_loop Initial Error]: {e}")

    while True:
        now = datetime.now()
        # 10분 정각 스케줄링 계산
        minute_offset = 10 - (now.minute % 10)
        target_time = (now + timedelta(minutes=minute_offset)).replace(second=2, microsecond=0)
        sleep_seconds = (target_time - now).total_seconds()

        print(f"[{now.strftime('%H:%M:%S')}] 다음 수집 예정 시각: {target_time.strftime('%H:%M:%S')} (약 {int(sleep_seconds)}초 대기)")
        await asyncio.sleep(sleep_seconds)

        try:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 10분 정각 정기 수집 시작")
            await run_market_pattern_collector_once()
        except Exception as e:
            print(f"[bb_pattern_collector_loop Error]: {e}")

# ===============================================================================================
# 통합 Lifespan 관리
# ===============================================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global krw_markets, _collect_tasks_started, _bb_pattern_collector_started
    if not _collect_tasks_started:
        krw_markets = await get_krw_markets()
        for chunk in chunk_markets(krw_markets, 50):
            asyncio.create_task(upbit_collector(chunk))
            asyncio.create_task(upbit_orderbook_collector(chunk))
        asyncio.create_task(reset_trade_counts())
        asyncio.create_task(trend_loop())
        start_bb_collector_once()

        if not _bb_pattern_collector_started:
            asyncio.create_task(bb_pattern_collector_loop())
            _bb_pattern_collector_started = True

        _collect_tasks_started = True
    yield

app.router.lifespan_context = lifespan

# ===============================================================================================
# 라우터 엔드포인트
# ===============================================================================================
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "markets": krw_markets})

@app.get("/alltrend", response_class=HTMLResponse)
async def alltrend(request: Request):
    return templates.TemplateResponse("alltrend.html", {"request": request, "markets": krw_markets})

@app.get("/top30trend", response_class=HTMLResponse)
async def t30trend(request: Request):
    return templates.TemplateResponse("top30trend.html", {"request": request, "markets": krw_markets})

@app.get("/bbtrend30", response_class=HTMLResponse)
async def bbtrend30(request: Request):
    return templates.TemplateResponse("bbtrend30.html", {"request": request, "markets": krw_markets})

@app.post("/api/bb-patterns/force-update")
async def force_bb_patterns_update():
    asyncio.create_task(run_market_pattern_collector_once())
    return {
        "status": "triggered",
        "message": "백그라운드에서 전체 코인 강제 재계산이 시작되었습니다."
    }


@app.get("/api/telegram/test")
async def test_telegram_alert():
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": ".env에 TELEGRAM_BOT_TOKEN 및 TELEGRAM_CHAT_ID가 설정되어 있지 않습니다."
            }
        )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    test_msg = (
        f"✅ <b>[mtPond Advisor] 텔레그램 연동 테스트 성공</b>\n"
        f"🕒 {now_str}\n"
        f"📡 스퀴즈 및 거래량 폭증 코인이 포착되면 요약 알림이 전송됩니다."
    )
    async with httpx.AsyncClient(timeout=10) as tg_client:
        ok = await send_telegram_message(tg_client, test_msg)
    if ok:
        return {"status": "ok", "message": "텔레그램 테스트 메시지 발송 성공"}
    return JSONResponse(status_code=500, content={"status": "error", "message": "텔레그램 메시지 발송 실패 (서버 로그 확인)"})


@app.get("/api/discord/test")
async def test_discord_alert():
    if not DISCORD_WEBHOOK_URL:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": ".env에 DISCORD_WEBHOOK_URL이 설정되어 있지 않습니다."
            }
        )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "username": "mtPond 레이더",
        "embeds": [{
            "title": "✅ [mtPond Advisor] 디스코드 웹훅 연동 테스트 성공",
            "description": f"🕒 {now_str}\n⚡ 스퀴즈 폭발 임박 및 🚀 거래량 폭증 코인 포착 시 이 채널로 알림이 전송됩니다.",
            "color": 0x38BDF8
        }]
    }
    async with httpx.AsyncClient(timeout=10) as dc_client:
        ok = await send_discord_webhook(dc_client, payload)
    if ok:
        return {"status": "ok", "message": "디스코드 테스트 메시지 발송 성공"}
    return JSONResponse(status_code=500, content={"status": "error", "message": "디스코드 메시지 발송 실패 (서버 로그 확인)"})

@app.get("/api/bb-patterns")
async def get_bb_patterns(
    limit: Optional[int] = 300,
    min_score: Optional[int] = None,
    only_recommended: Optional[str] = "false",
    only_squeeze: Optional[str] = "false",
    only_vol_spike: Optional[str] = "false",
    only_orderbook: Optional[str] = "false",
    activity_filter: Optional[str] = None  # 예: 'hot', 'normal', 'cold' 필터 지원 (선택사항)
):
    if bb_pattern_cache.get("status") == "initial":
        return JSONResponse(
            status_code=202,
            content={
                "status": "processing",
                "message": "서버 시작 후 최초 수집 작업이 진행 중입니다. 잠시 후 다시 호출해 주세요."
            }
        )

    is_only_rec = str(only_recommended).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_squeeze = str(only_squeeze).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_vol_spike = str(only_vol_spike).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_ob = str(only_orderbook).strip().lower() in ("true", "1", "t", "y", "yes")

    data = list(bb_pattern_cache.get("data", []))

    if is_only_rec:
        data = [
            item for item in data
            if item.get("recommendation") is not None and isinstance(item.get("recommendation"), dict)
        ]

    if is_only_squeeze:
        data = [
            item for item in data
            if item.get("squeeze_radar") is not None and isinstance(item.get("squeeze_radar"), dict)
        ]
        data.sort(key=lambda x: x["squeeze_radar"].get("score", 0), reverse=True)

    if is_only_vol_spike:
        data = [
            item for item in data
            if item.get("volume_radar") is not None and isinstance(item.get("volume_radar"), dict)
        ]
        data.sort(key=lambda x: x["volume_radar"].get("score", 0), reverse=True)

    if is_only_ob:
        data = [
            item for item in data
            if item.get("orderbook_radar") is not None and isinstance(item.get("orderbook_radar"), dict)
        ]
        data.sort(key=lambda x: x["orderbook_radar"].get("score", 0), reverse=True)

    if min_score is not None:
        data = [item for item in data if item.get("overall_score", 0) >= min_score]

    if activity_filter:
        act_key = activity_filter.strip().lower()
        data = [
            item for item in data
            if item.get("trade_activity", {}).get("activity_level") == act_key
        ]

    result_data = data[:limit] if limit is not None else data
    for item in result_data:
        item["order_flow"] = calculate_order_flow_signal(item["market"])
        item["orderbook_signal"] = calculate_orderbook_signal(item["market"])

    return {
        "status": bb_pattern_cache.get("status"),
        "updated": bb_pattern_cache.get("updated"),
        "btc_regime": bb_pattern_cache.get("btc_regime"),
        "total_analyzed": bb_pattern_cache.get("total_markets", 0),
        "recommended_count": bb_pattern_cache.get("recommended_count", 0),
        "squeeze_count": bb_pattern_cache.get("squeeze_count", 0),
        "vol_spike_count": bb_pattern_cache.get("vol_spike_count", 0),
        "ob_radar_count": bb_pattern_cache.get("ob_radar_count", 0),
        "result_count": len(result_data),
        "coins": result_data
    }


@app.get("/bb-patterns", response_class=HTMLResponse)
async def aiget_bb_patterns(
    request: Request,
    limit: Optional[int] = 150,
    min_score: Optional[int] = None,
    only_recommended: Optional[str] = "false",
    only_squeeze: Optional[str] = "false",
    only_vol_spike: Optional[str] = "false",
    only_orderbook: Optional[str] = "false"
):
    if bb_pattern_cache["status"] == "initial":
        return templates.TemplateResponse(
            "bb_patterns.html",
            {
                "request": request,
                "status": "initial",
                "message": "서버 시작 후 최초 수집 작업이 진행 중입니다. 잠시 후 새로고침해 주세요.",
                "coins": [],
                "updated": None,
                "total_analyzed": 0,
                "recommended_count": 0,
                "squeeze_count": 0,
                "vol_spike_count": 0,
                "ob_radar_count": 0,
                "only_recommended": False,
                "only_squeeze": False,
                "only_vol_spike": False,
                "only_orderbook": False
            }
        )

    is_only_rec = str(only_recommended).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_squeeze = str(only_squeeze).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_vol_spike = str(only_vol_spike).strip().lower() in ("true", "1", "t", "y", "yes")
    is_only_ob = str(only_orderbook).strip().lower() in ("true", "1", "t", "y", "yes")
    data = list(bb_pattern_cache.get("data", []))

    if is_only_rec:
        data = [
            item for item in data
            if item.get("recommendation") is not None and isinstance(item.get("recommendation"), dict)
        ]

    if is_only_squeeze:
        data = [
            item for item in data
            if item.get("squeeze_radar") is not None and isinstance(item.get("squeeze_radar"), dict)
        ]
        data.sort(key=lambda x: x["squeeze_radar"].get("score", 0), reverse=True)

    if is_only_vol_spike:
        data = [
            item for item in data
            if item.get("volume_radar") is not None and isinstance(item.get("volume_radar"), dict)
        ]
        data.sort(key=lambda x: x["volume_radar"].get("score", 0), reverse=True)

    if is_only_ob:
        data = [
            item for item in data
            if item.get("orderbook_radar") is not None and isinstance(item.get("orderbook_radar"), dict)
        ]
        data.sort(key=lambda x: x["orderbook_radar"].get("score", 0), reverse=True)

    if min_score is not None:
        data = [item for item in data if item.get("overall_score", 0) >= min_score]

    coins_to_render = data[:limit] if limit is not None else data
    for item in coins_to_render:
        item["order_flow"] = calculate_order_flow_signal(item["market"])
        item["orderbook_signal"] = calculate_orderbook_signal(item["market"])

    return templates.TemplateResponse(
        "bb_patterns.html",
        {
            "request": request,
            "status": bb_pattern_cache.get("status"),
            "updated": bb_pattern_cache.get("updated"),
            "total_analyzed": bb_pattern_cache.get("total_markets", 0),
            "recommended_count": bb_pattern_cache.get("recommended_count", 0),
            "squeeze_count": bb_pattern_cache.get("squeeze_count", 0),
            "vol_spike_count": bb_pattern_cache.get("vol_spike_count", 0),
            "ob_radar_count": bb_pattern_cache.get("ob_radar_count", 0),
            "coins": coins_to_render,
            "min_score": min_score,
            "limit": limit,
            "only_recommended": is_only_rec,
            "only_squeeze": is_only_squeeze,
            "only_vol_spike": is_only_vol_spike,
            "only_orderbook": is_only_ob
        }
    )

_advisor_ticker_cache: dict = {"ts": 0.0, "prices": {}}
_advisor_ticker_lock = asyncio.Lock()
_advisor_candle_cache: dict[tuple[int, str], tuple[float, list]] = {}
_ADVISOR_TICKER_TTL_SEC = 3.0
_ADVISOR_CANDLE_TTL_SEC = {3: 3.0, 15: 15.0, 60: 30.0}


@app.get("/api/advisor/market-states")
async def api_advisor_market_states():
    """중앙 캐시 기반 전체 KRW 시세·상장마켓·BTC 체력·패턴 상태 통합 API."""
    now = time.time()
    if (now - _advisor_ticker_cache["ts"]) >= _ADVISOR_TICKER_TTL_SEC or not _advisor_ticker_cache["prices"]:
        async with _advisor_ticker_lock:
            now_inner = time.time()
            if (now_inner - _advisor_ticker_cache["ts"]) >= _ADVISOR_TICKER_TTL_SEC or not _advisor_ticker_cache["prices"]:
                prices: dict[str, float] = {}
                for row in bb_pattern_cache.get("data", []) or []:
                    if isinstance(row, dict) and row.get("market") and row.get("price") is not None:
                        prices[row["market"]] = float(row["price"])
                try:
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        resp = await client.get(
                            "https://api.upbit.com/v1/ticker/all",
                            params={"quote_currencies": "KRW"},
                        )
                        if resp.status_code == 200 and isinstance(resp.json(), list):
                            for item in resp.json():
                                m = item.get("market")
                                p = item.get("trade_price")
                                if m and p is not None:
                                    prices[m] = float(p)
                except Exception:
                    pass
                if prices:
                    _advisor_ticker_cache["ts"] = now_inner
                    _advisor_ticker_cache["prices"] = prices

    return {
        "status": bb_pattern_cache.get("status", "ok"),
        "updated": bb_pattern_cache.get("updated"),
        "btc_regime": bb_pattern_cache.get("btc_regime"),
        "tradable_markets": list(krw_markets),
        "prices": _advisor_ticker_cache["prices"],
        "coins": bb_pattern_cache.get("data", []),
    }


@app.get("/api/advisor/candles/{interval}/{market}")
async def api_advisor_candles(interval: int, market: str, count: int = 25):
    """중앙 TTL 캐시 기반 분봉 조회 (다중 사용자 업비트 직접 호출 방지)."""
    if interval not in (1, 3, 5, 15, 30, 60):
        return JSONResponse({"status": "error", "message": "unsupported interval"}, status_code=400)
    safe_count = max(1, min(200, int(count)))
    cache_key = (interval, market)
    ttl = _ADVISOR_CANDLE_TTL_SEC.get(interval, 5.0)
    now = time.time()
    cached = _advisor_candle_cache.get(cache_key)
    if cached and (now - cached[0]) < ttl and len(cached[1]) >= safe_count:
        return {"market": market, "interval": interval, "candles": cached[1][:safe_count]}

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"https://api.upbit.com/v1/candles/minutes/{interval}",
                params={"market": market, "count": max(safe_count, 25)},
            )
            if resp.status_code == 200 and isinstance(resp.json(), list):
                rows = resp.json()
                _advisor_candle_cache[cache_key] = (now, rows)
                return {"market": market, "interval": interval, "candles": rows[:safe_count]}
    except Exception:
        pass
    return {"market": market, "interval": interval, "candles": (cached[1][:safe_count] if cached else [])}


# ===============================================================================================
# WebSocket 및 기타 API
# ===============================================================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            grid = []
            for market in krw_markets:
                market_data = trade_queues.get(market)
                if not market_data:
                    continue
                bid10 = round(sum(list(market_data['BID'])[-10:]), 0)
                ask10 = round(sum(list(market_data['ASK'])[-10:]), 0)
                bid30 = round(sum(list(market_data['BID'])[-30:]), 0)
                ask30 = round(sum(list(market_data['ASK'])[-30:]), 0)
                bid120 = round(sum(list(market_data['BID'])[-120:]), 0)
                ask120 = round(sum(list(market_data['ASK'])[-120:]), 0)
                bid240 = round(sum(list(market_data['BID'])[-240:]), 0)
                ask240 = round(sum(list(market_data['ASK'])[-240:]), 0)
                ratio10 = round((bid10 / ask10) * 100, 1) if ask10 > 0 else 0.0
                ratio30 = round((bid30 / ask30) * 100, 1) if ask30 > 0 else 0.0
                ratio120 = round((bid120 / ask120) * 100, 1) if ask120 > 0 else 0.0
                ratio240 = round((bid240 / ask240) * 100, 1) if ask240 > 0 else 0.0
                speed = trade_counts.get(market, 0)
                row = {
                    "market": market,
                    "speed": speed,
                    "order_flow": calculate_order_flow_signal(market),
                    "bid10": bid10,
                    "ask10": ask10,
                    "bid30": bid30,
                    "ask30": ask30,
                    "bid120": bid120,
                    "ask120": ask120,
                    "bid240": bid240,
                    "ask240": ask240,
                    "ratio10": ratio10,
                    "ratio30": ratio30,
                    "ratio120": ratio120,
                    "ratio240": ratio240,
                }
                grid.append(row)
            await websocket.send_json(grid)
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        raise
    except Exception:
        pass

@app.websocket("/ws/top30trend")
async def websocket_top30trend(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            result = []
            for market in krw_markets:
                market_data = trade_queues.get(market)
                if not market_data:
                    continue
                bid10 = round(sum(list(market_data['BID'])[-10:]), 0)
                ask10 = round(sum(list(market_data['ASK'])[-10:]), 0)
                bid30 = round(sum(list(market_data['BID'])[-30:]), 0)
                ask30 = round(sum(list(market_data['ASK'])[-30:]), 0)
                bid120 = round(sum(list(market_data['BID'])[-120:]), 0)
                ask120 = round(sum(list(market_data['ASK'])[-120:]), 0)
                bid240 = round(sum(list(market_data['BID'])[-240:]), 0)
                ask240 = round(sum(list(market_data['ASK'])[-240:]), 0)
                ratio10 = round((bid10 / ask10) * 100, 1) if ask10 > 0 else 0.0
                ratio30 = round((bid30 / ask30) * 100, 1) if ask30 > 0 else 0.0
                ratio120 = round((bid120 / ask120) * 100, 1) if ask120 > 0 else 0.0
                ratio240 = round((bid240 / ask240) * 100, 1) if ask240 > 0 else 0.0
                speed = trade_counts.get(market, 0)
                if bid30 > 10_000_000:
                    result.append({
                        "market": market,
                        "speed": speed,
                        "order_flow": calculate_order_flow_signal(market),
                        "bid10": bid10,
                        "ask10": ask10,
                        "bid30": bid30,
                        "ask30": ask30,
                        "bid120": bid120,
                        "ask120": ask120,
                        "bid240": bid240,
                        "ask240": ask240,
                        "ratio10": ratio10,
                        "ratio30": ratio30,
                        "ratio120": ratio120,
                        "ratio240": ratio240,
                    })
            result.sort(key=lambda x: x['speed'], reverse=True)
            top30 = result[:30]
            await websocket.send_json({
                "count": len(top30),
                "coins": top30
            })
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass

@app.get("/api/top30coins")
async def get_top30coins():
    top30 = get_top30_markets_internal(fallback_to_krw=False)
    if not top30 and krw_markets:
        top30 = krw_markets[:30]
    return JSONResponse(content={"markets": top30})

@app.get("/api/aitrendt30")
async def get_all_trends():
    return JSONResponse(content=jsonable_encoder(cross_memory))

@app.get("/api/bbtrend30")
async def api_bbtrend30(tf: str = None):
    if not bbtrend_cache["updated"]:
        return {"status": "initial", "message": "첫 수집 전입니다. 잠시 후 다시 시도하세요."}
    if bbtrend_cache["status"] == "empty" and not bbtrend_cache["timeframes"]:
        return {"status": "empty", "message": "현재 /api/top30coins 결과가 없거나 캔들 수집 불가.", "updated": bbtrend_cache["updated"]}
    if tf:
        if tf not in bbtrend_cache["timeframes"]:
            return {"status": "error", "message": f"지원하지 않는 타임프레임: {tf}", "available": list(bbtrend_cache["timeframes"].keys())}
        return {
            "status": bbtrend_cache["status"],
            "updated": bbtrend_cache["updated"],
            "markets_used": bbtrend_cache["markets_used"],
            "timeframe": tf,
            "data": bbtrend_cache["timeframes"][tf]
        }
    return {
        "status": bbtrend_cache["status"],
        "updated": bbtrend_cache["updated"],
        "markets_used": bbtrend_cache["markets_used"],
        "timeframes": bbtrend_cache["timeframes"]
    }

@app.post("/api/bbtrend30/force")
async def api_bbtrend30_force():
    async with _FORCE_LOCK:
        await _run_bb_collection_once()
    return {
        "status": bbtrend_cache["status"],
        "updated": bbtrend_cache["updated"],
        "markets_used": bbtrend_cache["markets_used"]
    }

@app.get("/privacy", response_class=HTMLResponse)
async def privacy(request: Request):
    return templates.TemplateResponse("privacy.html", {"request": request})