
import os
import json
import requests
from datetime import datetime, timezone, timedelta
from openai import OpenAI

# ==================================
# BRE SMC GPT - XAUUSD SCANNER
# ==================================

TD_KEY = os.getenv("TWELVEDATA_API_KEY")
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID")
AI_KEY = os.getenv("OPENAI_API_KEY")
AI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")

SYMBOL = "XAU/USD"
TIMEFRAMES = {
    "H4": ("4h", 240),
    "H1": ("1h", 60),
    "M15": ("15min", 15),
    "M5": ("5min", 5)
}



def send_telegram(message):
    if not TG_TOKEN or not TG_CHAT:
        raise ValueError("TELEGRAM_BOT_TOKEN atau TELEGRAM_CHAT_ID kosong")

    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"

    response = requests.post(
        url,
        data={
            "chat_id": TG_CHAT,
            "text": message
        },
        timeout=20
    )

    if not response.ok:
        raise RuntimeError(
            f"Telegram Error {response.status_code}: {response.text}"
        )



def get_candles(interval, minutes):
    url = "https://api.twelvedata.com/time_series"

    response = requests.get(
        url,
        params={
            "symbol": SYMBOL,
            "interval": interval,
            "outputsize": 100,
            "timezone": "UTC",
            "order": "ASC",
            "apikey": TD_KEY
        },
        timeout=30
    )

    data = response.json()

    if "values" not in data:
        raise Exception(data.get("message", "Data candle tidak tersedia"))

    candles = []

    for item in data["values"]:
        candle_time = datetime.fromisoformat(
            item["datetime"].replace("Z", "+00:00")
        )

        if candle_time.tzinfo is None:
            candle_time = candle_time.replace(tzinfo=timezone.utc)

        candle_time = candle_time.astimezone(timezone.utc)

        # Abaikan candle yang belum selesai
        if candle_time + timedelta(minutes=minutes) > datetime.now(timezone.utc):
            continue

        candles.append({
            "time": candle_time.isoformat(),
            "open": float(item["open"]),
            "high": float(item["high"]),
            "low": float(item["low"]),
            "close": float(item["close"])
        })

    if len(candles) < 20:
        raise Exception("Jumlah candle belum mencukupi")

    return candles


def get_structure(candles):
    highs = []
    lows = []

    for i in range(2, len(candles) - 2):
        if candles[i]["high"] > max(
            candles[j]["high"]
            for j in range(i - 2, i + 3) if j != i
        ):
            highs.append((i, candles[i]["high"]))

        if candles[i]["low"] < min(
            candles[j]["low"]
            for j in range(i - 2, i + 3) if j != i
        ):
            lows.append((i, candles[i]["low"]))

    if len(highs) < 2 or len(lows) < 2:
        return "NETRAL", "BELUM ADA BOS"

    bullish = (
        highs[-1][1] > highs[-2][1]
        and lows[-1][1] > lows[-2][1]
    )

    bearish = (
        highs[-1][1] < highs[-2][1]
        and lows[-1][1] < lows[-2][1]
    )

    last_close = candles[-1]["close"]

    if bullish:
        bias = "BULLISH"
    elif bearish:
        bias = "BEARISH"
    else:
        bias = "NETRAL"

    if last_close > highs[-1][1]:
        structure = "BOS BULLISH"
    elif last_close < lows[-1][1]:
        structure = "BOS BEARISH"
    else:
        structure = "BELUM ADA BOS"

    return bias, structure


def get_sweep(candles):
    previous = candles[-11:-1]
    last = candles[-1]

    previous_low = min(c["low"] for c in previous)
    previous_high = max(c["high"] for c in previous)

    if last["low"] < previous_low and last["close"] > previous_low:
        return "BULLISH LIQUIDITY SWEEP", last["low"]

    if last["high"] > previous_high and last["close"] < previous_high:
        return "BEARISH LIQUIDITY SWEEP", last["high"]

    return "TIDAK ADA SWEEP", None


def get_fvg(candles):
    a = candles[-3]
    c = candles[-1]

    if c["low"] > a["high"]:
        return "BULLISH FVG"

    if c["high"] < a["low"]:
        return "BEARISH FVG"

    return "TIDAK ADA FVG"


def get_order_block(candles, direction):
    recent = candles[-8:-1]

    if direction == "BUY":
        for candle in reversed(recent):
            if candle["close"] < candle["open"]:
                return "BULLISH OB"

    if direction == "SELL":
        for candle in reversed(recent):
            if candle["close"] > candle["open"]:
                return "BEARISH OB"

    return "TIDAK ADA OB"


def analyze_market(data):
    h4_bias, h4_structure = get_structure(data["H4"])
    h1_bias, h1_structure = get_structure(data["H1"])

    m15_bias, m15_structure = get_structure(data["M15"])
    m5_bias, m5_structure = get_structure(data["M5"])

    m15_sweep, m15_sweep_price = get_sweep(data["M15"])
    m5_sweep, m5_sweep_price = get_sweep(data["M5"])

    m15_fvg = get_fvg(data["M15"])
    m5_fvg = get_fvg(data["M5"])

    direction = "WAIT"
    reason = []

    if h4_bias == "BULLISH" and h1_bias == "BULLISH":
        direction = "BUY"

    elif h4_bias == "BEARISH" and h1_bias == "BEARISH":
        direction = "SELL"

    if direction == "BUY":
        sweep_ok = (
            m15_sweep == "BULLISH LIQUIDITY SWEEP"
            or m5_sweep == "BULLISH LIQUIDITY SWEEP"
        )

        structure_ok = (
            m5_structure == "BOS BULLISH"
            or m15_structure == "BOS BULLISH"
        )

        zone_ok = (
            m5_fvg == "BULLISH FVG"
            or m15_fvg == "BULLISH FVG"
            or get_order_block(data["M5"], "BUY") == "BULLISH OB"
        )

        if not sweep_ok:
            reason.append("Belum ada bullish liquidity sweep")
        if not structure_ok:
            reason.append("Belum ada bullish BOS")
        if not zone_ok:
            reason.append("Belum ada zona FVG/OB bullish")

        if not (sweep_ok and structure_ok and zone_ok):
            direction = "WAIT"

    elif direction == "SELL":
        sweep_ok = (
            m15_sweep == "BEARISH LIQUIDITY SWEEP"
            or m5_sweep == "BEARISH LIQUIDITY SWEEP"
        )

        structure_ok = (
            m5_structure == "BOS BEARISH"
            or m15_structure == "BOS BEARISH"
        )

        zone_ok = (
            m5_fvg == "BEARISH FVG"
            or m15_fvg == "BEARISH FVG"
            or get_order_block(data["M5"], "SELL") == "BEARISH OB"
        )

        if not sweep_ok:
            reason.append("Belum ada bearish liquidity sweep")
        if not structure_ok:
            reason.append("Belum ada bearish BOS")
        if not zone_ok:
            reason.append("Belum ada zona FVG/OB bearish")

        if not (sweep_ok and structure_ok and zone_ok):
            direction = "WAIT"

    else:
        reason.append("Arah H4 dan H1 belum sejalan")

    entry = data["M5"][-1]["close"]
    sl = None
    tp = None

    if direction == "BUY":
        sweep_prices = [
            p for p in [m15_sweep_price, m5_sweep_price]
            if p is not None
        ]
        sl = min(sweep_prices) if sweep_prices else None

        if sl is None or sl >= entry:
            direction = "WAIT"
            reason.append("Stop loss BUY tidak valid")
        else:
            risk = entry - sl
            tp = entry + (risk * 2)

    elif direction == "SELL":
        sweep_prices = [
            p for p in [m15_sweep_price, m5_sweep_price]
            if p is not None
        ]
        sl = max(sweep_prices) if sweep_prices else None

        if sl is None or sl <= entry:
            direction = "WAIT"
            reason.append("Stop loss SELL tidak valid")
        else:
            risk = sl - entry
            tp = entry - (risk * 2)

    return {
        "signal": direction,
        "entry": entry if direction != "WAIT" else None,
        "sl": sl if direction != "WAIT" else None,
        "tp": tp if direction != "WAIT" else None,
        "h4": h4_bias,
        "h1": h1_bias,
        "m15": m15_bias,
        "m5": m5_bias,
        "h4_structure": h4_structure,
        "h1_structure": h1_structure,
        "m15_structure": m15_structure,
        "m5_structure": m5_structure,
        "m15_sweep": m15_sweep,
        "m5_sweep": m5_sweep,
        "m15_fvg": m15_fvg,
        "m5_fvg": m5_fvg,
        "reason": reason
    }


def ask_gpt(result):
    if not AI_KEY:
        return "Analisis GPT tidak tersedia: OPENAI_API_KEY belum diatur."

    try:
        client = OpenAI(api_key=AI_KEY)

        response = client.responses.create(
            model=AI_MODEL,
            instructions=(
                "Kamu adalah analis XAUUSD berbasis SMC. "
                "Jelaskan data yang diberikan dengan bahasa Indonesia sederhana. "
                "Jangan mengarang harga, jangan mengubah sinyal rule-based, "
                "dan jangan menyuruh membuka transaksi jika status WAIT. "
                "Berikan ringkasan singkat tentang struktur, liquidity, dan risiko."
            ),
            input=json.dumps(result, ensure_ascii=False)
        )

        return response.output_text

    except Exception as e:
        return f"Analisis GPT gagal: {str(e)[:250]}"


def main():
    if not all([TD_KEY, TG_TOKEN, TG_CHAT]):
        raise Exception("Secret Twelve Data atau Telegram belum lengkap")

    try:
        data = {}

        for name, settings in TIMEFRAMES.items():
            interval, minutes = settings
            data[name] = get_candles(interval, minutes)

        result = analyze_market(data)
        gpt_text = ask_gpt(result)

        now = datetime.now(timezone.utc).strftime("%d-%m-%Y %H:%M UTC")

        message = f"""
BRE SMC GPT
XAUUSD MARKET REPORT

Waktu: {now}

SIGNAL: {result['signal']}

HARGA TERAKHIR: {result['entry'] if result['entry'] is not None else data['M5'][-1]['close']}

ENTRY: {result['entry'] if result['entry'] is not None else '-'}
STOP LOSS: {result['sl'] if result['sl'] is not None else '-'}
TAKE PROFIT: {result['tp'] if result['tp'] is not None else '-'}

MULTI TIMEFRAME
H4: {result['h4']} | {result['h4_structure']}
H1: {result['h1']} | {result['h1_structure']}
M15: {result['m15']} | {result['m15_structure']}
M5: {result['m5']} | {result['m5_structure']}

LIQUIDITY
M15: {result['m15_sweep']}
M5: {result['m5_sweep']}

IMBALANCE
M15: {result['m15_fvg']}
M5: {result['m5_fvg']}

ALASAN WAIT
{chr(10).join(result['reason']) if result['reason'] else 'Konfirmasi rule-based terpenuhi'}

ANALISIS GPT
{gpt_text}

Catatan: Sinyal otomatis berbasis aturan, bukan jaminan profit.
Periksa chart broker sebelum mengambil keputusan.
"""

        send_telegram(message.strip())
        print("Laporan berhasil dikirim ke Telegram.")

    except Exception as e:
        error_message = f"BRE SMC GPT ERROR\n{str(e)[:800]}"

        try:
            send_telegram(error_message)
        except Exception:
            pass

        raise


if __name__ == "__main__":
    main()
