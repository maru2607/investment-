"""
ETF押し目判定スクリプト

watchlist.json に登録された銘柄について、平日22:30のシグナルチェックと
同じ5指標で「押し目かどうか」だけを判定し、signals.json に出力する。

判定指標(該当数を数える方式。売りシグナルは出さない):
- RSI(14) が 35 以下
- CCI(14) が -100 以下(ボラティリティの高い銘柄は -150 以下)
- 50日移動平均線からの乖離が -3% 以下
- 200日移動平均線からの乖離が -5% 以下
- 過去1年(252営業日)高値からの下落率が -10% 以下

表示ラベルは該当数と200日線位置で決める。10年に1回あるかないかの暴落でだけ
出る「暴落買い時」(株式ETFのみ、1年高値-30%以下＋200日線-15%以下＋
RSI≤35かCCI≤-100)を最優先する。
これはスポット買いの目安であり、買い推奨ではない。

GitHub Actions から定期実行されることを想定。
"""

import json
import os
import time
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# GitHub Actions ではリポジトリのチェックアウト先が GITHUB_WORKSPACE に入っているので、
# それを優先的に使う(analyze.py の設置場所が多少ズレても watchlist.json を正しく見つけられるように)。
_workspace = os.environ.get("GITHUB_WORKSPACE")
ROOT = Path(_workspace) if _workspace else Path(__file__).resolve().parent
WATCHLIST_PATH = ROOT / "watchlist.json"
SIGNALS_PATH = ROOT / "signals.json"

LOOKBACK_DAYS = 730  # 200日MAと252日高値を安定して計算するため2年分取得する

# yfinance のシンボル表記ゆれ対策。
# 「BTC」「ETH」のままだと暗号資産ではない別証券を指してしまうため、正式シンボルへ寄せる。
SYMBOL_ALIASES = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
}

# ボラティリティが高く、CCI -100 ではシグナルが頻出しすぎる銘柄。
# 過去3年の実測で、CCI(14) が -150 以下になる日の割合が全銘柄で 6〜8% に揃うため、
# この4銘柄だけ CCI の閾値を -150 にする(他は -100)。
HIGH_VOLATILITY_SYMBOLS = {"BTC-USD", "ETH-USD", "SPXL", "SOXL", "QLD"}
LEVERAGED_SYMBOLS = {"SPXL", "SOXL", "QLD"}
LEVERAGE_MULTIPLIER = {"SPXL": 3, "SOXL": 3, "QLD": 2}

# QLD(レバナスETF)は通常の5指標・暴落買い時には含めず、タイミング枠として別判定する。
# 買い: CCI(14) -150以下、または1年高値から-35%以下(QQQ-20%相当の目安)。
# 売り: CCI(14) +150以上。金額はタイミング枠合計50万〜100万円の内側で上限10万円程度。
TIMING_FRAME_SYMBOLS = {"QLD"}
TIMING_BUY_CCI_THRESHOLD = -150
TIMING_SELL_CCI_THRESHOLD = 150
TIMING_BUY_DRAWDOWN_THRESHOLD = -35

# レバレッジ遊び枠の買いゾーン。メインの5指標とは別の物差しで、
# 1年高値からの下落率がこの深さに達したら「遊び枠:買いゾーン」を併記する。
# SOXLは半導体約30社に限定されるため安心基準の対象外とし、2026-12-11に除外した。
PLAY_ZONE_DRAWDOWN = {"SPXL": -60}

CCI_THRESHOLD_NORMAL = -100
CCI_THRESHOLD_HIGH_VOL = -150

RSI_THRESHOLD = 35
MA50_DEV_THRESHOLD = -3
MA200_DEV_THRESHOLD = -5
DRAWDOWN_THRESHOLD = -10

# 暴落買い時(2026-12-17追加、同日厳格化)。10年に1回あるかないか、
# 「あの年は下がったよね」級の暴落でだけ出る判定。対象は株式ETFのみで、
# 値動きの大きいSPXL・GLDM・暗号資産は対象外(SPXLは遊び枠-60%で別判定)。
# 通常の「買い時寄り」は200日線-5%以内が条件のため暴落では出ないので、別枠で持つ。
CRASH_SYMBOLS = {"VOO", "QQQ", "VGK", "VT", "VYM"}
CRASH_DRAWDOWN_THRESHOLD = -30
CRASH_MA200_DEV_THRESHOLD = -15
CRASH_CCI_THRESHOLD = -100


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calc_cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    cci = (tp - sma) / (0.015 * mad.replace(0, np.nan))
    return cci


def analyze_ticker(symbol: str, name: str):
    fetch_symbol = SYMBOL_ALIASES.get(symbol, symbol)
    high_vol = fetch_symbol in HIGH_VOLATILITY_SYMBOLS
    cci_threshold = CCI_THRESHOLD_HIGH_VOL if high_vol else CCI_THRESHOLD_NORMAL

    df = yf.download(fetch_symbol, period=f"{LOOKBACK_DAYS}d", interval="1d", progress=False, auto_adjust=True)
    if df.empty or len(df) < 260:
        return {
            "symbol": symbol,
            "name": name,
            "error": "十分な価格データを取得できませんでした",
        }

    # yfinance が MultiIndex 列を返す場合に対応
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 場中・日付跨ぎで Close が NaN の未確定バーが混ざることがあるため除去する
    df = df.dropna(subset=["Close"])
    if len(df) < 260:
        return {
            "symbol": symbol,
            "name": name,
            "error": "十分な価格データを取得できませんでした",
        }

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    price_last = float(close.iloc[-1])

    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    ma50_dev_pct = (price_last - ma50) / ma50 * 100 if pd.notna(ma50) else None
    ma200_dev_pct = (price_last - ma200) / ma200 * 100 if pd.notna(ma200) else None

    high_1y = close.rolling(252, min_periods=100).max().iloc[-1]
    drawdown_pct = (price_last - high_1y) / high_1y * 100 if pd.notna(high_1y) else None

    rsi = calc_rsi(close).iloc[-1]
    cci = calc_cci(high, low, close).iloc[-1]

    # --- 5指標の該当判定 ---
    hits = []

    if pd.notna(rsi) and rsi <= RSI_THRESHOLD:
        hits.append(f"RSI({rsi:.1f})が{RSI_THRESHOLD}以下で売られすぎ")

    if pd.notna(cci) and cci <= cci_threshold:
        hits.append(f"CCI({cci:.1f})が{cci_threshold}以下で売られすぎ")

    if ma50_dev_pct is not None and ma50_dev_pct <= MA50_DEV_THRESHOLD:
        hits.append(f"50日線より{ma50_dev_pct:.1f}%下")

    if ma200_dev_pct is not None and ma200_dev_pct <= MA200_DEV_THRESHOLD:
        hits.append(f"200日線より{ma200_dev_pct:.1f}%下")

    if drawdown_pct is not None and drawdown_pct <= DRAWDOWN_THRESHOLD:
        hits.append(f"1年高値から{drawdown_pct:.1f}%下落")

    hit_count = len(hits)
    if hit_count >= 2:
        signal = "strong"
    elif hit_count == 1:
        signal = "dip"
    else:
        signal = "none"

    # 長期トレンドの状態(200日線との位置関係)。押し目の質を見分けるための併記情報。
    if ma200_dev_pct is None:
        trend_label = None
    elif ma200_dev_pct <= MA200_DEV_THRESHOLD:
        trend_label = "長期トレンドが崩れた下落"
    else:
        trend_label = "長期トレンドを維持した押し目"

    # 判断寄りの表示ラベル(2026-12-09追加)。該当指標の数と200日線の位置で決める。
    # 「買い時寄り」もスポット買いの目安であり、買い推奨ではない。
    # 暴落買い時は他の判定より優先する。対象は株式ETFのみ。
    crash_buy = (
        fetch_symbol in CRASH_SYMBOLS
        and drawdown_pct is not None
        and drawdown_pct <= CRASH_DRAWDOWN_THRESHOLD
        and ma200_dev_pct is not None
        and ma200_dev_pct <= CRASH_MA200_DEV_THRESHOLD
        and ((pd.notna(rsi) and rsi <= RSI_THRESHOLD) or (pd.notna(cci) and cci <= CRASH_CCI_THRESHOLD))
    )
    timing_buy = bool(
        fetch_symbol in TIMING_FRAME_SYMBOLS
        and (
            (pd.notna(cci) and cci <= TIMING_BUY_CCI_THRESHOLD)
            or (drawdown_pct is not None and drawdown_pct <= TIMING_BUY_DRAWDOWN_THRESHOLD)
        )
    )
    timing_sell = bool(
        fetch_symbol in TIMING_FRAME_SYMBOLS
        and pd.notna(cci)
        and cci >= TIMING_SELL_CCI_THRESHOLD
    )
    if fetch_symbol in TIMING_FRAME_SYMBOLS:
        # QLDは5指標の該当数では判定しない。表示用のhitsもタイミング基準だけに絞る。
        hits = []
        if pd.notna(cci) and cci <= TIMING_BUY_CCI_THRESHOLD:
            hits.append(f"CCI({cci:.1f})が{TIMING_BUY_CCI_THRESHOLD}以下で買い基準")
        if drawdown_pct is not None and drawdown_pct <= TIMING_BUY_DRAWDOWN_THRESHOLD:
            hits.append(f"1年高値から{drawdown_pct:.1f}%下落し買い基準")
        if timing_sell:
            hits.append(f"CCI({cci:.1f})が+{TIMING_SELL_CCI_THRESHOLD}以上で売り基準")
        hit_count = len(hits)
        signal = "timing_buy" if timing_buy else "timing_sell" if timing_sell else "none"
        verdict = "タイミング枠：買い基準" if timing_buy else "タイミング枠：売り基準" if timing_sell else "平常"
        verdict_reason = "QLD直接判定" if timing_buy or timing_sell else None
        trend_label = None
    elif crash_buy:
        verdict = "暴落買い時"
        verdict_reason = "10年に1回級の下落"
    elif hit_count == 0:
        verdict = "平常"
        verdict_reason = None
    elif ma200_dev_pct is not None and ma200_dev_pct <= MA200_DEV_THRESHOLD:
        verdict = "様子見"
        verdict_reason = "下げ止まり待ち"
    elif hit_count >= 2:
        verdict = "買い時寄り"
        verdict_reason = "トレンド維持の押し目"
    else:
        verdict = "様子見"
        verdict_reason = "押し目が浅い"

    return {
        "symbol": symbol,
        "name": name,
        "price": round(price_last, 2),
        "rsi14": round(float(rsi), 2) if pd.notna(rsi) else None,
        "cci14": round(float(cci), 2) if pd.notna(cci) else None,
        "cci_threshold": cci_threshold,
        "ma50_deviation_pct": round(float(ma50_dev_pct), 2) if ma50_dev_pct is not None else None,
        "ma200_deviation_pct": round(float(ma200_dev_pct), 2) if ma200_dev_pct is not None else None,
        "drawdown_from_1y_high_pct": round(float(drawdown_pct), 2) if drawdown_pct is not None else None,
        "high_volatility": high_vol,
        "leveraged": fetch_symbol in LEVERAGED_SYMBOLS,
        "leverage_multiplier": LEVERAGE_MULTIPLIER.get(fetch_symbol),
        "timing_frame": fetch_symbol in TIMING_FRAME_SYMBOLS,
        "timing_buy": timing_buy,
        "timing_sell": timing_sell,
        "timing_buy_cci_threshold": TIMING_BUY_CCI_THRESHOLD if fetch_symbol in TIMING_FRAME_SYMBOLS else None,
        "timing_sell_cci_threshold": TIMING_SELL_CCI_THRESHOLD if fetch_symbol in TIMING_FRAME_SYMBOLS else None,
        "timing_buy_drawdown_threshold": TIMING_BUY_DRAWDOWN_THRESHOLD if fetch_symbol in TIMING_FRAME_SYMBOLS else None,
        "play_zone": bool(
            fetch_symbol in PLAY_ZONE_DRAWDOWN
            and drawdown_pct is not None
            and drawdown_pct <= PLAY_ZONE_DRAWDOWN[fetch_symbol]
        ),
        "play_zone_threshold": PLAY_ZONE_DRAWDOWN.get(fetch_symbol),
        "trend_label": trend_label,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "signal": signal,
        "hit_count": hit_count,
        "hits": hits,
    }


def _fetch_last_close(symbol):
    """直近終値と前日終値を返す。失敗したら (None, None, None)。"""
    for _ in range(3):
        try:
            df = yf.download(symbol, period="7d", interval="1d", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                close = df["Close"].dropna()
                if len(close):
                    prev = float(close.iloc[-2]) if len(close) >= 2 else None
                    return float(close.iloc[-1]), str(close.index[-1].date()), prev
        except Exception:
            pass
        time.sleep(3)
    return None, None, None


def fetch_market_panic():
    """市場全体のパニック度を VIX の直近終値で取得する(2026-12-10追加)。

    VIX は米国市場全体の不安度を見る背景情報で、個別銘柄の判定には使わない。
    米10年金利(^TNX、値は%)とドル円(JPY=X)も背景情報として添える(2026-12-28追加)。
    取得に失敗した項目は省略し、本体の判定は止めない。全て失敗したら None。
    区分: 20未満=平常 / 20〜30=やや警戒 / 30〜40=警戒 / 40以上=パニック。
    """
    market = {}
    vix, vix_date, _ = _fetch_last_close("^VIX")
    if vix is not None:
        if vix < 20:
            label = "平常"
        elif vix < 30:
            label = "やや警戒"
        elif vix < 40:
            label = "警戒"
        else:
            label = "パニック"
        market.update({"vix": round(vix, 1), "vix_date": vix_date, "panic_label": label})
    tnx, tnx_date, tnx_prev = _fetch_last_close("^TNX")
    if tnx is not None:
        market.update({
            "tnx": round(tnx, 2),
            "tnx_date": tnx_date,
            "tnx_change": round(tnx - tnx_prev, 2) if tnx_prev is not None else None,
        })
    usdjpy, usdjpy_date, usdjpy_prev = _fetch_last_close("JPY=X")
    if usdjpy is not None:
        market.update({
            "usdjpy": round(usdjpy, 1),
            "usdjpy_date": usdjpy_date,
            "usdjpy_change": round(usdjpy - usdjpy_prev, 1) if usdjpy_prev is not None else None,
        })
    return market or None


def _sanitize(obj):
    """NaN/Infinityなど非JSON準拠の値を再帰的にNoneへ置換する(壊れたJSON出力を防ぐ安全策)。"""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def load_previous_results():
    """前回の signals.json から銘柄ごとの結果を読む(取得失敗時のフォールバック用)。"""
    try:
        prev = json.loads(SIGNALS_PATH.read_text(encoding="utf-8"))
        return {r["symbol"]: r for r in prev.get("results", []) if "error" not in r}
    except Exception:
        return {}


def main():
    watchlist = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    previous = load_previous_results()
    results = []
    for item in watchlist["tickers"]:
        try:
            result = analyze_ticker(item["symbol"], item.get("name", item["symbol"]))
        except Exception as e:
            result = {"symbol": item["symbol"], "name": item.get("name"), "error": str(e)}
        # 15分ごとの更新では一時的な取得失敗があり得るため、前回の正常値を引き継ぐ
        if "error" in result and item["symbol"] in previous:
            result = {**previous[item["symbol"]], "stale": True}
        results.append(result)

    output = {
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "market": fetch_market_panic(),
        "results": results,
        "has_active_signal": any(r.get("signal") in ("dip", "strong", "timing_buy", "timing_sell") for r in results),
    }

    output = _sanitize(output)

    # allow_nan=False: 万一NaN/Infinityが紛れ込んだ場合、ここで例外を出してActionsのログに
    # 表示させる(黙って壊れたJSONを書き出さないようにするため)
    SIGNALS_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {SIGNALS_PATH} with {len(results)} tickers.")


if __name__ == "__main__":
    main()
