
import os
import json
import csv
import logging
from datetime import datetime, timezone

import requests
import pandas as pd
from openai import OpenAI

# BRE SMC GPT - analisis dan simulasi, bukan auto trading.

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip()
SYMBOL = os.getenv("YAHOO_SYMBOL", "XAUUSD=X").strip()

STATE_FILE = "state_gpt.json"
SIGNALS_FILE = "signals_gpt.csv"
HISTORY_FILE = "history_gpt.csv"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("BRE-SMC")


def now_text():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "signal_count": 0,
            "last_signal_key": "",
            "open_trades": []
        }


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def telegram(message):
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Token Telegram atau Chat ID belum diisi.")

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"

    for start in range(0, len(message), 3900):
        part = message[start:start + 3900]

        response = requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "text": part,
                "disable_web_page_preview": True
            },
            timeout=25
        )

        try:
            result = response.json()
        except ValueError:
            result = {"description": response.text[:500]}

        if not response.ok or not result.get("ok"):
            raise RuntimeError(
                f"Telegram HTTP {response.status_code}: {result}"
            )


def get_candles(interval, period):
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        + SYMBOL
    )

    response = requests.get(
        url,
        params={
            "interval": interval,
            "range": period
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )
    response.raise_for_status()

    data = response.json()
    result = (data.get("chart", {}).get("result") or [None])[0]

    if result is None:
        raise RuntimeError(
            f"Yahoo tidak memberi data: {data.get('chart', {}).get('error')}"
        )

    timestamps = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]

    rows = []

    for i, stamp in enumerate(timestamps):
        values = [
            quote.get(key, [None] * len(timestamps))[i]
            for key in ["open", "high", "low", "close", "volume"]
        ]

        if any(value is None for value in values[:4]):
            continue

        rows.append({
            "time": pd.to_datetime(stamp, unit="s", utc=True),
            "open": float(values[0]),
            "high": float(values[1]),
            "low": float(values[2]),
            "close": float(values[3]),
            "volume": float(values[4] or 0)
        })

    if not rows:
        raise RuntimeError("Data candle kosong dari Yahoo Finance.")

    df = pd.DataFrame(rows).set_index("time").sort_index()
    return df


def closed_candles(df, minutes):
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=minutes)
    return df[df.index <= cutoff].copy()


def make_h4(h1):
    result = h1.resample(
        "4h", label="right", closed="right"
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()

    boundary = pd.Timestamp.now(tz="UTC").floor("4h")
    return result[result.index <= boundary]


def get_pivots(df):
    highs = []
    lows = []

    h = df["high"].tolist()
    l = df["low"].tolist()

    for i in range(2, len(df) - 2):
        if h[i] == max(h[i-2:i+3]):
            highs.append(h[i])

        if l[i] == min(l[i-2:i+3]):
            lows.append(l[i])

    return highs, lows


def get_bias(df):
    if len(df) < 30:
        return "NEUTRAL"

    highs, lows = get_pivots(df)

    if len(highs) < 2 or len(lows) < 2:
        return "NEUTRAL"

    if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
        return "BULLISH"

    if highs[-1] < highs[-2] and lows[-1] < lows[-2]:
        return "BEARISH"

    return "NEUTRAL"


def get_atr(df):
    previous = df["close"].shift(1)

    ranges = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous).abs(),
        (df["low"] - previous).abs()
    ], axis=1).max(axis=1)

    value = ranges.rolling(14).mean().iloc[-1]

    if pd.isna(value) or value <= 0:
        value = (df["high"] - df["low"]).tail(14).mean()

    return float(value)


def liquidity_sweep(df):
    if len(df) < 22:
        return None

    previous = df.iloc[-21:-1]
    last = df.iloc[-1]

    old_low = previous["low"].min()
    old_high = previous["high"].max()

    if last["low"] < old_low and last["close"] > old_low:
        return "BUY"

    if last["high"] > old_high and last["close"] < old_high:
        return "SELL"

    return None


def structure_break(df):
    if len(df) < 14:
        return None

    previous = df.iloc[-13:-1]
    last = df.iloc[-1]

    if last["close"] > previous["high"].max():
        return "BUY"

    if last["close"] < previous["low"].min():
        return "SELL"

    return None


def has_fvg(df, direction):
    if len(df) < 3:
        return False

    first = df.iloc[-3]
    last = df.iloc[-1]

    if direction == "BUY":
        return last["low"] > first["high"]

    return last["high"] < first["low"]


def has_order_block(df, direction):
    recent = df.iloc[-9:-1]

    for _, candle in recent.iloc[::-1].iterrows():
        if direction == "BUY" and candle["close"] < candle["open"]:
            return True

        if direction == "SELL" and candle["close"] > candle["open"]:
            return True

    return False


def analyze(h4, h1, m15, m5):
    bias4 = get_bias(h4)
    bias1 = get_bias(h1)

    price = float(m5["close"].iloc[-1])

    sweep = liquidity_sweep(m15) or liquidity_sweep(m5)
    bos = structure_break(m5) or structure_break(m15)

    direction = None

    if bias4 == "BULLISH" and bias1 == "BULLISH":
        if sweep == "BUY" and bos == "BUY":
            direction = "BUY"

    if bias4 == "BEARISH" and bias1 == "BEARISH":
        if sweep == "SELL" and bos == "SELL":
            direction = "SELL"

    fvg = has_fvg(m5, direction) if direction else False
    ob = has_order_block(m5, direction) if direction else False

    result = {
        "signal": "WAIT",
        "price": price,
        "h4": bias4,
        "h1": bias1,
        "sweep": sweep or "Tidak ada",
        "bos": bos or "Tidak ada",
        "fvg": fvg,
        "ob": ob,
        "reason": "Konfirmasi SMC belum lengkap."
    }

    if direction and (fvg or ob):
        risk = max(get_atr(m5) * 1.5, price * 0.001)

        if direction == "BUY":
            sl = price - risk
            tp1 = price + risk * 1.5
            tp2 = price + risk * 2
        else:
            sl = price + risk
            tp1 = price - risk * 1.5
            tp2 = price - risk * 2

        result.update({
            "signal": direction,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "reason": "Bias H4/H1 selaras, sweep dan BOS searah, FVG atau OB terdeteksi."
        })

    return result


def ask_gpt(result, candle_time):
    if not API_KEY:
        return "OPENAI_API_KEY belum diisi."

    client = OpenAI(api_key=API_KEY)

    prompt = (
        "Kamu analis XAUUSD dengan pendekatan SMC. "
        "Jelaskan data berikut dalam bahasa Indonesia yang mudah dipahami. "
        "Jangan mengubah sinyal BUY, SELL, atau WAIT dari sistem. "
        "Jangan mengarang harga atau berita. Maksimal 4 kalimat. "
        "Sebutkan alasan dan risiko. Ini analisis edukasi, bukan kepastian. "
        f"Waktu candle M5: {candle_time}. "
        f"Data: {json.dumps(result, ensure_ascii=False)}"
    )

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        max_output_tokens=220
    )

    return response.output_text.strip()


def write_csv(filename, row, fields):
    exists = os.path.exists(filename)

    with open(filename, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def evaluate_trades(state, m5):
    remaining = []

    for trade in state.get("open_trades", []):
        later = m5[m5.index.astype(str) > trade["time"]]
        outcome = None

        for stamp, candle in later.iterrows():
            if trade["direction"] == "BUY":
                hit_sl = candle["low"] <= trade["sl"]
                hit_tp = candle["high"] >= trade["tp1"]
            else:
                hit_sl = candle["high"] >= trade["sl"]
                hit_tp = candle["low"] <= trade["tp1"]

            if hit_sl and hit_tp:
                outcome = "AMBIGUOUS"
                break

            if hit_sl:
                outcome = "SL"
                break

            if hit_tp:
                outcome = "TP1"
                break

        if outcome:
            write_csv(
                HISTORY_FILE,
                {
                    "signal_time": trade["time"],
                    "direction": trade["direction"],
                    "entry": trade["entry"],
                    "sl": trade["sl"],
                    "tp1": trade["tp1"],
                    "result": outcome
                },
                ["signal_time", "direction", "entry", "sl", "tp1", "result"]
            )
        else:
            remaining.append(trade)

    state["open_trades"] = remaining


def main():
    state = load_state()

    try:
        m5 = closed_candles(get_candles("5m", "5d"), 5)
        m15 = closed_candles(get_candles("15m", "1mo"), 15)
        h1 = closed_candles(get_candles("60m", "3mo"), 60)
        h4 = make_h4(h1)

        if min(len(m5), len(m15), len(h1), len(h4)) < 35:
            raise RuntimeError("Candle belum cukup untuk analisis.")

        evaluate_trades(state, m5)

        result = analyze(h4, h1, m15, m5)
        candle_time = m5.index[-1].strftime("%Y-%m-%d %H:%M UTC")
        signal_key = candle_time + ":" + result["signal"]

        try:
            gpt_note = ask_gpt(result, candle_time)
        except Exception as error:
            gpt_note = "GPT API gagal: " + str(error)[:300]

        if result["signal"] in ("BUY", "SELL"):
            if signal_key != state.get("last_signal_key"):
                state["signal_count"] += 1
                state["last_signal_key"] = signal_key

                state.setdefault("open_trades", []).append({
                    "time": str(m5.index[-1]),
                    "direction": result["signal"],
                    "entry": result["price"],
                    "sl": result["sl"],
                    "tp1": result["tp1"]
                })

                write_csv(
                    SIGNALS_FILE,
                    {
                        "number": state["signal_count"],
                        "time": candle_time,
                        "signal": result["signal"],
                        "entry": result["price"],
                        "sl": result["sl"],
                        "tp1": result["tp1"],
                        "tp2": result["tp2"]
                    },
                    ["number", "time", "signal", "entry", "sl", "tp1", "tp2"]
                )

        message = (
            "BRE SMC GPT - LAPORAN XAUUSD\n"
            f"Waktu scan: {now_text()}\n"
            f"Sumber harga: Yahoo Finance ({SYMBOL})\n"
            f"Candle M5 tertutup: {candle_time}\n\n"
            f"KEPUTUSAN: {result['signal']}\n"
            f"Harga: {result['price']:.3f}\n"
            f"Bias H4: {result['h4']}\n"
            f"Bias H1: {result['h1']}\n"
            f"Liquidity sweep: {result['sweep']}\n"
            f"BOS: {result['bos']}\n"
            f"FVG: {result['fvg']} | OB: {result['ob']}\n"
        )

        if result["signal"] in ("BUY", "SELL"):
            message += (
                f"SL simulasi: {result['sl']:.3f}\n"
                f"TP1 simulasi: {result['tp1']:.3f}\n"
                f"TP2 simulasi: {result['tp2']:.3f}\n"
            )

        message += (
            f"\nAlasan: {result['reason']}\n\n"
            f"Analisis GPT:\n{gpt_note}\n\n"
            f"Pengujian: {state['signal_count']}/30 sinyal BUY/SELL.\n"
            "WAIT tidak dihitung sebagai sinyal trading.\n"
            "Hasil TP/SL hanya simulasi, bukan transaksi broker."
        )

        telegram(message)
        save_state(state)

        log.info("Laporan berhasil dikirim.")

    except Exception as error:
        log.exception("Scan gagal.")

        try:
            telegram(
                "BRE SMC GPT - SCAN GAGAL\n"
                f"Waktu: {now_text()}\n"
                f"Error: {str(error)[:2000]}"
            )
        except Exception:
            log.exception("Telegram juga gagal mengirim notifikasi error.")

        raise


if __name__ == "__main__":
    main()
