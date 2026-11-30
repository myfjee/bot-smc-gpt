import os
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from openai import OpenAI

# BRE SMC GPT - educational signal scanner; NOT an auto-trading system.
# All prices are supplied by Twelve Data. GPT may explain/evaluate a rule-based setup,
# but it cannot invent prices or bypass the deterministic confirmation gate.

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "state_gpt.json"
HISTORY_FILE = ROOT / "history_gpt.csv"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5").strip()
SYMBOL = os.getenv("TD_SYMBOL", "XAU/USD").strip()
SCAN_INTERVAL = os.getenv("SCAN_INTERVAL", "5min").strip()

TIMEFRAMES = {"H4": "4h", "H1": "1h", "M15": "15min", "M5": "5min"}
HISTORY_COLUMNS = [
    "signal_id", "created_utc", "candle_time_utc", "symbol", "direction",
    "entry_low", "entry_high", "stop_loss", "take_profit_1", "take_profit_2",
    "status", "result", "exit_time_utc", "reason"
]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_signal_candle": "", "open_trade": None}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def ensure_history():
    if not HISTORY_FILE.exists():
        with HISTORY_FILE.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=HISTORY_COLUMNS).writeheader()


def append_history(row):
    ensure_history()
    with HISTORY_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writerow({k: row.get(k, "") for k in HISTORY_COLUMNS})


def update_history(signal_id, updates):
    ensure_history()
    rows = []
    with HISTORY_FILE.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    changed = False
    for row in rows:
        if row.get("signal_id") == signal_id:
            row.update({k: str(v) for k, v in updates.items()})
            changed = True
    if changed:
        with HISTORY_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def fetch_candles(interval, outputsize=120):
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVEDATA_API_KEY,
        "timezone": "UTC",
        "format": "JSON",
    }
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise RuntimeError(f"Twelve Data error ({interval}): {payload.get('message', payload)}")
    candles = []
    for item in reversed(payload["values"]):
        candles.append({
            "time": item["datetime"],
            "open": float(item["open"]),
            "high": float(item["high"]),
            "low": float(item["low"]),
            "close": float(item["close"]),
        })
    if len(candles) < 30:
        raise RuntimeError(f"Data {interval} kurang: hanya {len(candles)} candle.")
    return candles


def pivots(candles, left=2, right=2):
    highs, lows = [], []
    for i in range(left, len(candles) - right):
        h = candles[i]["high"]
        l = candles[i]["low"]
        if all(h > candles[j]["high"] for j in range(i-left, i)) and \
           all(h >= candles[j]["high"] for j in range(i+1, i+right+1)):
            highs.append((i, h))
        if all(l < candles[j]["low"] for j in range(i-left, i)) and \
           all(l <= candles[j]["low"] for j in range(i+1, i+right+1)):
            lows.append((i, l))
    return highs, lows


def market_structure(candles):
    highs, lows = pivots(candles)
    if len(highs) < 2 or len(lows) < 2:
        return {"bias": "NEUTRAL", "bos": "NONE", "choch": "NONE",
                "swing_high": None, "swing_low": None}
    last_high, prev_high = highs[-1][1], highs[-2][1]
    last_low, prev_low = lows[-1][1], lows[-2][1]
    close = candles[-1]["close"]
    if last_high > prev_high and last_low > prev_low:
        bias = "BULLISH"
    elif last_high < prev_high and last_low < prev_low:
        bias = "BEARISH"
    else:
        bias = "RANGE"
    bos = "NONE"
    choch = "NONE"
    prior_close = candles[-2]["close"]
    if close > last_high and prior_close <= last_high:
        bos = "BULLISH"
        if bias == "BEARISH":
            choch = "BULLISH"
    elif close < last_low and prior_close >= last_low:
        bos = "BEARISH"
        if bias == "BULLISH":
            choch = "BEARISH"
    return {"bias": bias, "bos": bos, "choch": choch,
            "swing_high": last_high, "swing_low": last_low}


def liquidity_sweep(candles):
    highs, lows = pivots(candles[:-1])
    last = candles[-1]
    sweep = "NONE"
    level = None
    if highs:
        level = highs[-1][1]
        if last["high"] > level and last["close"] < level:
            sweep = "BEARISH"
    if lows:
        level = lows[-1][1]
        if last["low"] < level and last["close"] > level:
            sweep = "BULLISH"
    return {"sweep": sweep, "level": level}


def fair_value_gap(candles):
    if len(candles) < 3:
        return {"type": "NONE", "low": None, "high": None}
    a, c = candles[-3], candles[-1]
    if c["low"] > a["high"]:
        return {"type": "BULLISH", "low": a["high"], "high": c["low"]}
    if c["high"] < a["low"]:
        return {"type": "BEARISH", "low": c["high"], "high": a["low"]}
    return {"type": "NONE", "low": None, "high": None}


def order_block(candles, direction):
    # Simple mechanical approximation: last opposite candle among prior 8 candles.
    for c in reversed(candles[-9:-1]):
        if direction == "BULLISH" and c["close"] < c["open"]:
            return {"low": c["low"], "high": c["high"]}
        if direction == "BEARISH" and c["close"] > c["open"]:
            return {"low": c["low"], "high": c["high"]}
    return None


def atr(candles, period=14):
    trs = []
    for i in range(1, len(candles)):
        cur, prev = candles[i], candles[i-1]
        trs.append(max(cur["high"]-cur["low"],
                       abs(cur["high"]-prev["close"]),
                       abs(cur["low"]-prev["close"])))
    return sum(trs[-period:]) / min(period, len(trs))


def build_analysis(data):
    structs = {tf: market_structure(data[tf]) for tf in data}
    sweep15 = liquidity_sweep(data["M15"])
    sweep5 = liquidity_sweep(data["M5"])
    fvg5 = fair_value_gap(data["M5"])
    latest5 = data["M5"][-1]
    h4, h1 = structs["H4"], structs["H1"]

    direction = "NONE"
    if h4["bias"] == h1["bias"] and h4["bias"] in ("BULLISH", "BEARISH"):
        direction = h4["bias"]

    # Require location-based liquidity sweep and M5 structure confirmation.
    sweep = sweep15["sweep"] if sweep15["sweep"] != "NONE" else sweep5["sweep"]
    m5_confirm = structs["M5"]["bos"] == direction or structs["M5"]["choch"] == direction
    m15_confirm = structs["M15"]["bos"] == direction or structs["M15"]["choch"] == direction
    fvg_ok = fvg5["type"] == direction
    ob = order_block(data["M5"], direction) if direction in ("BULLISH", "BEARISH") else None

    gate = (
        direction in ("BULLISH", "BEARISH")
        and sweep == direction
        and (m5_confirm or m15_confirm)
        and (fvg_ok or ob is not None)
        and ob is not None
    )

    result = {
        "symbol": SYMBOL,
        "candle_time": latest5["time"],
        "last_price": latest5["close"],
        "timeframes": structs,
        "liquidity": {"M15": sweep15, "M5": sweep5},
        "M5_FVG": fvg5,
        "candidate_direction": direction,
        "M5_order_block": ob,
        "rule_gate_passed": bool(gate),
        "rule_notes": [
            "H4 and H1 bias must align",
            "Liquidity sweep must match direction",
            "M5 or M15 BOS/CHoCH must confirm direction",
            "M5 FVG or approximate order block must exist",
            "Entry zone uses the M5 opposite-candle order-block approximation",
        ],
    }
    return result, gate, direction, ob


def ask_gpt(analysis, direction, ob, data):
    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = {
        "market_evidence": analysis,
        "task": (
            "Review this XAUUSD SMC setup. The deterministic rule gate already passed. "
            "Do not invent prices or indicators. Return JSON only with keys: "
            "decision (BUY, SELL, WAIT), confidence (0-100), explanation (max 500 chars), "
            "invalidation_note (max 200 chars). Reject as WAIT if evidence is contradictory. "
            "BUY corresponds to BULLISH and SELL to BEARISH."
        )
    }
    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=(
            "You are BRE SMC GPT, a cautious technical-analysis reviewer. "
            "You do not predict certainty, do not fabricate market data, and never advise "
            "oversizing or removing a stop loss. Output valid JSON only."
        ),
        input=json.dumps(prompt),
    )
    raw = response.output_text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    parsed = json.loads(raw)
    decision = parsed.get("decision", "WAIT").upper()
    expected = "BUY" if direction == "BULLISH" else "SELL"
    if decision not in ("BUY", "SELL", "WAIT") or decision != expected:
        decision = "WAIT"
    return {
        "decision": decision,
        "confidence": max(0, min(100, int(parsed.get("confidence", 0)))),
        "explanation": str(parsed.get("explanation", ""))[:500],
        "invalidation_note": str(parsed.get("invalidation_note", ""))[:200],
    }


def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    response = requests.post(url, data={
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "disable_web_page_preview": "true",
    }, timeout=20)
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram error: {result}")


def fmt(value):
    return f"{float(value):.2f}"


def evaluate_open_trade(state, latest_candle):
    trade = state.get("open_trade")
    if not trade or latest_candle["time"] <= trade["candle_time"]:
        return
    hit_sl = latest_candle["low"] <= trade["stop_loss"] if trade["direction"] == "BUY" else latest_candle["high"] >= trade["stop_loss"]
    hit_tp = latest_candle["high"] >= trade["tp1"] if trade["direction"] == "BUY" else latest_candle["low"] <= trade["tp1"]
    if hit_sl and hit_tp:
        result, status = "AMBIGUOUS", "CLOSED"
    elif hit_sl:
        result, status = "LOSS", "CLOSED"
    elif hit_tp:
        result, status = "WIN", "CLOSED"
    else:
        return
    update_history(trade["signal_id"], {
        "status": status, "result": result,
        "exit_time_utc": latest_candle["time"],
        "reason": "SL touched" if result == "LOSS" else (
            "TP1 touched" if result == "WIN" else "SL and TP1 touched in same candle; order unknown"
        )
    })
    send_telegram(
        f"BRE SMC GPT | HASIL TRADE\n"
        f"{trade['direction']} {SYMBOL}\n"
        f"Hasil: {result}\n"
        f"Candle: {latest_candle['time']}\n"
        f"Catatan: {('urutan sentuhan tidak diketahui' if result == 'AMBIGUOUS' else 'TP1/SL tersentuh')}"
    )
    state["open_trade"] = None


def performance_text():
    ensure_history()
    with HISTORY_FILE.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    closed = [r for r in rows if r.get("result") in ("WIN", "LOSS")]
    wins = sum(1 for r in closed if r["result"] == "WIN")
    losses = sum(1 for r in closed if r["result"] == "LOSS")
    rate = (wins / len(closed) * 100) if closed else 0
    return f"Trade selesai: {len(closed)} | Win: {wins} | Loss: {losses} | Win rate: {rate:.1f}%"


def main():
    missing = [name for name, val in {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "TWELVEDATA_API_KEY": TWELVEDATA_API_KEY,
        "TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN,
        "TELEGRAM_CHAT_ID": TELEGRAM_CHAT_ID,
    }.items() if not val]
    if missing:
        raise RuntimeError("Secrets belum lengkap: " + ", ".join(missing))

    ensure_history()
    data = {tf: fetch_candles(interval) for tf, interval in TIMEFRAMES.items()}
    state = load_state()
    evaluate_open_trade(state, data["M5"][-1])

    analysis, gate, direction, ob = build_analysis(data)
    candle_time = analysis["candle_time"]

    # Keep only one hypothetical signal open at a time so outcomes cannot overwrite each other.
    if state.get("open_trade"):
        save_state(state)
        print("Masih ada satu sinyal simulasi OPEN; menunggu TP1/SL sebelum sinyal baru.")
        return

    # One decision per newly closed/latest M5 candle; scheduled runs can repeat.
    if candle_time == state.get("last_signal_candle"):
        save_state(state)
        print("Candle ini sudah diproses. Tidak mengirim sinyal duplikat.")
        return

    state["last_signal_candle"] = candle_time
    if not gate:
        save_state(state)
        print("WAIT: rule gate SMC belum lengkap.")
        return

    gpt = ask_gpt(analysis, direction, ob, data)
    if gpt["decision"] == "WAIT":
        save_state(state)
        print("GPT menolak setup; WAIT.")
        return

    entry_low, entry_high = sorted([float(ob["low"]), float(ob["high"])])
    entry_mid = (entry_low + entry_high) / 2
    current_atr = atr(data["M5"])
    buffer = max(current_atr * 0.15, 0.01)
    if gpt["decision"] == "BUY":
        sl = entry_low - buffer
        risk = entry_mid - sl
        tp1, tp2 = entry_mid + risk, entry_mid + 2 * risk
    else:
        sl = entry_high + buffer
        risk = sl - entry_mid
        tp1, tp2 = entry_mid - risk, entry_mid - 2 * risk

    # Avoid nonsensical levels or a setup too far from current price.
    current = float(analysis["last_price"])
    if risk <= 0 or abs(current - entry_mid) > max(current_atr * 2.5, risk * 3):
        save_state(state)
        print("WAIT: entry zone terlalu jauh atau risk tidak valid.")
        return

    signal_id = f"GPT-{int(time.time())}"
    row = {
        "signal_id": signal_id, "created_utc": utc_now(),
        "candle_time_utc": candle_time, "symbol": SYMBOL,
        "direction": gpt["decision"], "entry_low": entry_low, "entry_high": entry_high,
        "stop_loss": sl, "take_profit_1": tp1, "take_profit_2": tp2,
        "status": "OPEN", "result": "", "exit_time_utc": "",
        "reason": gpt["explanation"],
    }
    append_history(row)
    state["open_trade"] = {
        "signal_id": signal_id, "direction": gpt["decision"],
        "candle_time": candle_time, "stop_loss": sl, "tp1": tp1,
    }
    save_state(state)

    msg = (
        f"BRE SMC GPT | SINYAL {gpt['decision']}\n"
        f"Pair: {SYMBOL}\n"
        f"Entry zone: {fmt(entry_low)} - {fmt(entry_high)}\n"
        f"SL: {fmt(sl)}\nTP1: {fmt(tp1)}\nTP2: {fmt(tp2)}\n"
        f"Confidence model: {gpt['confidence']}% (bukan probabilitas win)\n"
        f"Candle M5 UTC: {candle_time}\n"
        f"Alasan: {gpt['explanation']}\n"
        f"Invalidasi: {gpt['invalidation_note']}\n"
        f"{performance_text()}\n"
        f"Catatan: simulasi sinyal, bukan eksekusi broker. Verifikasi harga/spread sebelum keputusan."
    )
    send_telegram(msg)
    print(msg)


if __name__ == "__main__":
    main()
