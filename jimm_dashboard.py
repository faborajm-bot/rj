"""
JIMM CLAUDE DASHBOARD - Python / Streamlit version
Run:  pip install streamlit yfinance pandas numpy
      streamlit run jimm_dashboard.py
"""
import numpy as np
import pandas as pd

# JIMM (MAMA + MACD + EMA) inputs - same as the Pine script
ICL, IBL, J_LEN = 40, 120, 200
M_FAST, M_SLOW = 0.1, 0.01
MD_FAST, MD_SLOW, MD_SIG = 48, 104, 36
WARMUP = 200          # first bars are ignored (indicators not settled yet)
# Momentum filter (RSI + ADX/DMI, Wilder smoothing like Pine ta.rsi / ta.dmi)
RSI_LEN, ADX_LEN = 14, 14
RSI_BULL, RSI_BEAR, ADX_MIN = 55, 45, 20
TZ = "Asia/Kolkata"

SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BSE",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA",
    "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH",
    "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INFY", "INDIGO", "JSWSTEEL", "JIOFIN", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "MAXHEALTH", "NTPC", "NESTLEIND", "ONGC", "POWERGRID",
    "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN", "SUNPHARMA", "TCS",
    "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
]


# ---------------------------------------------------------------- F&O universe
FNO_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
FNO_CACHE = "fno_symbols.csv"          # saved next to this script; you can also edit it by hand
FNO_INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SYMBOL", "UNDERLYING"}


def load_fno_symbols():
    """All stock F&O underlyings, from NSE's lot-size file.
    Order: fresh download -> fno_symbols.csv saved earlier -> None (caller falls back to NIFTY 50)."""
    import io, os
    import requests

    here = os.path.dirname(os.path.abspath(__file__))
    cache = os.path.join(here, FNO_CACHE)
    text = None
    try:
        r = requests.get(FNO_URL, timeout=20, headers={
            "User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*", "Referer": "https://www.nseindia.com/"})
        if r.status_code == 200 and "SYMBOL" in r.text.upper():
            text = r.text
            with open(cache, "w", encoding="utf-8") as f:
                f.write(text)
    except Exception:
        pass
    if text is None and os.path.exists(cache):
        text = open(cache, encoding="utf-8").read()
    if text is None:
        return None
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    df.columns = [c.strip().upper() for c in df.columns]
    col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[1]
    syms = [str(s).strip().upper() for s in df[col].dropna()]
    return sorted({s for s in syms if s and s not in FNO_INDICES})


# ---------------------------------------------------------------- signal logic
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def mama_fama(src, m_fast=M_FAST, m_slow=M_SLOW):
    """Ehlers MAMA / FAMA, bar-by-bar port of the Pine code (nz() = 0 before the first bars)."""
    from math import atan, pi
    n = len(src)
    P = 6                                   # padding so that lags up to 6 read 0 (= nz of na)
    S = [0.0] * (n + P); sm = [0.0] * (n + P); de = [0.0] * (n + P)
    i1a = [0.0] * (n + P); q1a = [0.0] * (n + P)
    i2a = [0.0] * (n + P); q2a = [0.0] * (n + P)
    rea = [0.0] * (n + P); ima = [0.0] * (n + P)
    pera = [0.0] * (n + P); pha = [0.0] * (n + P)
    mama = [0.0] * n; fama = [0.0] * n
    for t in range(n):
        x = t + P
        S[x] = src[t]
        sm[x] = (4 * S[x] + 3 * S[x - 1] + 2 * S[x - 2] + S[x - 3]) / 10
        pp = pera[x - 1]
        k = 0.075 * pp + 0.54
        de[x] = (0.0962 * sm[x] + 0.5769 * sm[x - 2] - 0.5769 * sm[x - 4] - 0.0962 * sm[x - 6]) * k
        q1 = (0.0962 * de[x] + 0.5769 * de[x - 2] - 0.5769 * de[x - 4] - 0.0962 * de[x - 6]) * k
        i1 = de[x - 3]
        q1a[x] = q1; i1a[x] = i1
        jI = (0.0962 * i1 + 0.5769 * i1a[x - 2] - 0.5769 * i1a[x - 4] - 0.0962 * i1a[x - 6]) * k
        jQ = (0.0962 * q1 + 0.5769 * q1a[x - 2] - 0.5769 * q1a[x - 4] - 0.0962 * q1a[x - 6]) * k
        i2 = 0.2 * (i1 - jQ) + 0.8 * i2a[x - 1]
        q2 = 0.2 * (q1 + jI) + 0.8 * q2a[x - 1]
        re = 0.2 * (i2 * i2a[x - 1] + q2 * q2a[x - 1]) + 0.8 * rea[x - 1]
        im = 0.2 * (i2 * q2a[x - 1] - q2 * i2a[x - 1]) + 0.8 * ima[x - 1]
        i2a[x] = i2; q2a[x] = q2; rea[x] = re; ima[x] = im
        p = 0.0
        if im != 0 and re != 0:
            a = atan(im / re)
            if a != 0:
                p = 2 * pi / a
        p = min(p, 1.5 * pp)
        p = max(p, 0.67 * pp)
        p = max(6.0, min(50.0, p))
        pera[x] = 0.2 * p + 0.8 * pp
        phase = atan(q1 / i1) * 180 / pi if i1 != 0 else 0.0
        delta = max(pha[x - 1] - phase, 1.0)
        pha[x] = phase
        alpha = max(m_fast / delta, m_slow)
        prev_m = mama[t - 1] if t else src[t]
        prev_f = fama[t - 1] if t else src[t]
        mama[t] = alpha * src[t] + (1 - alpha) * prev_m
        fama[t] = 0.5 * alpha * mama[t] + (1 - 0.5 * alpha) * prev_f
    return np.array(mama), np.array(fama)


def jimm_core(df: pd.DataFrame) -> pd.DataFrame:
    """All JIMM series for one timeframe. df needs High, Low, Close."""
    d = df.dropna(subset=["High", "Low", "Close"])
    close = d["Close"]
    ema_icl, ema_ibl, ema_j = ema(close, ICL), ema(close, IBL), ema(close, J_LEN)
    mama, fama = mama_fama(((d["High"] + d["Low"]) / 2).to_numpy(float))
    macd = ema(close, MD_FAST) - ema(close, MD_SLOW)

    above = ((close > ema_icl) & (close > ema_ibl) & (close > ema_j)).to_numpy()
    below = ((close < ema_icl) & (close < ema_ibl) & (close < ema_j)).to_numpy()
    long_entry = above & (mama > fama) & (macd.to_numpy() > 0)
    short_entry = below & (mama < fama) & (macd.to_numpy() < 0)

    # pos: 1 = green dots running, -1 = red dots running, 0 = flat (stateful, like the Pine script)
    n = len(d)
    pos = np.full(n, np.nan)
    cur = 0
    for i in range(WARMUP, n):
        if cur == 1 and below[i]:
            cur = 0
        elif cur == -1 and above[i]:
            cur = 0
        if cur == 0:
            if long_entry[i]:
                cur = 1
            elif short_entry[i]:
                cur = -1
        pos[i] = cur
    return pd.DataFrame({"close": close, "icl40": ema_icl, "ibl120": ema_ibl, "j200": ema_j,
                         "mama": mama, "fama": fama, "macd": macd, "SIGNAL": pos}, index=d.index)


def jimm_signal(df: pd.DataFrame) -> pd.Series:
    """+1 BUY (green dots), -1 SELL (red dots), 0 FLAT, NaN = not enough data."""
    return jimm_core(df)["SIGNAL"]


OHLC = {"High": "max", "Low": "min", "Close": "last"}


def htf_signal(df5: pd.DataFrame, minutes: int) -> pd.Series:
    """Signal on a higher timeframe built from 5m candles (NSE bars start 09:15)."""
    bars = (df5[["High", "Low", "Close"]]
            .resample(f"{minutes}min", origin="start_day", offset="9h15min")
            .agg(OHLC).dropna())
    return align_to(jimm_signal(bars), df5.index)


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing (Pine ta.rma)."""
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def momentum_core(df: pd.DataFrame) -> pd.DataFrame:
    """RSI + ADX/DMI momentum. MOM: +1 = bullish momentum, -1 = bearish, 0 = weak / no momentum.
    Bull: RSI > 55 and rising, ADX > 20, +DI > -DI.  Bear: RSI < 45 and falling, ADX > 20, -DI > +DI."""
    d = df.dropna(subset=["High", "Low", "Close"])
    h, l, c = d["High"], d["Low"], d["Close"]

    delta = c.diff()
    up, dn = rma(delta.clip(lower=0), RSI_LEN), rma((-delta).clip(lower=0), RSI_LEN)
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = rsi.where(dn != 0, 100.0).where(up.notna())

    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=d.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, ADX_LEN)
    pdi = 100 * rma(plus_dm, ADX_LEN) / atr
    mdi = 100 * rma(minus_dm, ADX_LEN) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = rma(dx.fillna(0), ADX_LEN)

    strong = adx > ADX_MIN
    bull = (rsi > RSI_BULL) & (rsi > rsi.shift()) & strong & (pdi > mdi)
    bear = (rsi < RSI_BEAR) & (rsi < rsi.shift()) & strong & (mdi > pdi)
    mom = pd.Series(np.where(bull, 1.0, np.where(bear, -1.0, 0.0)), index=d.index)
    mom[rsi.isna() | adx.isna()] = np.nan
    return pd.DataFrame({"rsi": rsi, "adx": adx, "+di": pdi, "-di": mdi, "MOM": mom}, index=d.index)


def tf_bars(df5, df60, df1d, tf):
    """Candles for one timeframe (same sources as all_signals)."""
    if tf == "5M":
        return df5
    if tf in ("15M", "90M"):
        mins = 15 if tf == "15M" else 90      # 90M bars: 09:15, 10:45, 12:15, 13:45, 15:15 (as on TradingView NSE)
        return (df5[["High", "Low", "Close"]]
                .resample(f"{mins}min", origin="start_day", offset="9h15min").agg(OHLC).dropna())
    if tf in ("1H", "4H"):
        if _ok(df60):
            h = df60.dropna(subset=["High", "Low", "Close"])
            return make_4h(h) if tf == "4H" else h
        mins = 240 if tf == "4H" else 60
        return (df5[["High", "Low", "Close"]]
                .resample(f"{mins}min", origin="start_day", offset="9h15min").agg(OHLC).dropna())
    return df1d if _ok(df1d) else None


def signal_components(df: pd.DataFrame) -> pd.DataFrame:
    """Every number behind the signal, to compare with TradingView."""
    return jimm_core(df).join(momentum_core(df)).round(4)


def align_to(s: pd.Series, idx) -> pd.Series:
    """Map a higher-timeframe signal onto the 5m index (completed bars only, no look-ahead)."""
    aligned = s.shift(1).reindex(idx, method="ffill")
    if len(s):
        aligned.iloc[-1] = s.iloc[-1]  # latest bar uses the developing HTF bar, like TradingView
    return aligned


TF_ORDER = ["1D", "4H", "1H", "90M", "15M", "5M"]


def make_4h(df60: pd.DataFrame) -> pd.DataFrame:
    """NSE 4H candles from hourly candles: 09:15-13:15 and 13:15-15:30 (same as TradingView)."""
    return (df60[["High", "Low", "Close"]]
            .resample("4h", origin="start_day", offset="9h15min").agg(OHLC).dropna())


def _ok(df):
    return df is not None and len(df.dropna(subset=["High", "Low", "Close"])) > 0


def all_signals(df5, df60, df1d) -> dict:
    """Signal series (on the 5m index) for every timeframe."""
    idx = df5.index
    out = {"5M": jimm_signal(df5), "15M": htf_signal(df5, 15), "90M": htf_signal(df5, 90)}
    if _ok(df60):
        out["1H"] = align_to(jimm_signal(df60), idx)
        out["4H"] = align_to(jimm_signal(make_4h(df60)), idx)
    else:
        out["1H"] = htf_signal(df5, 60)
        out["4H"] = htf_signal(df5, 240)
    if _ok(df1d):
        out["1D"] = align_to(jimm_signal(df1d), idx)
    else:
        out["1D"] = pd.Series(np.nan, index=idx)
    return out


def analyse_symbol(df5, df60=None, df1d=None, tfs=("1H", "15M", "5M"), mom_tf="1H") -> dict | None:
    df5 = df5.dropna(subset=["High", "Low", "Close"])
    if len(df5) < 50:
        return None
    sig = all_signals(df5, df60, df1d)
    tfs = [x for x in TF_ORDER if x in tfs]

    strong = pd.Series(0.0, index=df5.index)
    ok = pd.concat([sig[x].notna() for x in tfs], axis=1).all(axis=1)
    strong[ok & pd.concat([sig[x] == 1 for x in tfs], axis=1).all(axis=1)] = 1.0
    strong[ok & pd.concat([sig[x] == -1 for x in tfs], axis=1).all(axis=1)] = -1.0

    changed = (strong != 0) & (strong != strong.shift(1).fillna(0))
    last_dir, last_time, prev_dir, prev_time = 0, None, 0, None
    ev = strong.index[changed]
    if len(ev) >= 1:
        last_time = ev[-1]
        last_dir = int(strong[last_time])
    if len(ev) >= 2:                      # the signal (dot) just before the last one
        prev_time = ev[-2]
        prev_dir = int(strong[prev_time])

    today = df5.index[-1].date()
    prev = df5[df5.index.date < today]["Close"]
    prev_close = prev.iloc[-1] if len(prev) else np.nan
    price = df5["Close"].iloc[-1]

    def v(x):
        x = x.iloc[-1]
        return None if pd.isna(x) else int(x)

    mom = dict(mom=None, rsi=np.nan, adx=np.nan)
    mb = tf_bars(df5, df60, df1d, mom_tf)
    if mb is not None and len(mb) > 3 * ADX_LEN:
        m = momentum_core(mb).iloc[-1]          # latest (developing) bar, like TradingView
        mom = dict(mom=None if pd.isna(m["MOM"]) else int(m["MOM"]), rsi=m["rsi"], adx=m["adx"])

    return dict(
        **mom,
        price=price,
        change=(price - prev_close) / prev_close * 100 if prev_close else np.nan,
        sigs={k: v(s) for k, s in sig.items()},
        last_dir=last_dir, last_time=last_time,
        prev_dir=prev_dir, prev_time=prev_time,
    )


# ---------------------------------------------------------------- data + table
def fetch_all(symbols):
    """5m (59 days), 1H (700 days) and 1D (5 years) candles from Yahoo Finance.
    Returns ({sym: 5m}, {sym: 1H}, {sym: 1D}). 4H is built from 1H.
    Long history is needed because EMA 200 / slow M need hundreds of bars to settle."""
    import yfinance as yf

    def clean(frame, t):
        d = frame[t].dropna(how="all")
        d.index = d.index.tz_convert(TZ) if d.index.tz else d.index.tz_localize("UTC").tz_convert(TZ)
        return d

    def clean_daily(frame, t):
        d = frame[t].dropna(how="all")
        i = pd.DatetimeIndex(d.index)
        i = i.tz_convert(TZ) if i.tz else i.tz_localize(TZ)
        d.index = i.normalize()
        return d

    out5, out60, out1d = {}, {}, {}
    CHUNK = 40
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tickers = [s + ".NS" for s in part]
        try:
            raw = yf.download(tickers, period="59d", interval="5m", group_by="ticker",
                              threads=True, progress=False, auto_adjust=False)
            raw60 = yf.download(tickers, period="700d", interval="1h", group_by="ticker",
                                threads=True, progress=False, auto_adjust=False)
            raw1d = yf.download(tickers, period="5y", interval="1d", group_by="ticker",
                                threads=True, progress=False, auto_adjust=False)
        except Exception:
            continue
        for s, tk in zip(part, tickers):
            try:
                out5[s] = clean(raw, tk)
            except Exception:
                continue
            try:
                out60[s] = clean(raw60, tk)
            except Exception:
                pass
            try:
                out1d[s] = clean_daily(raw1d, tk)
            except Exception:
                pass
    return out5, out60, out1d


def label(s):
    return "NO DATA" if s is None else {1: "BUY", -1: "SELL", 0: "FLAT"}[s]


def build_table(data, data60=None, data1d=None, tfs=("1H", "15M", "5M"), mom_tf="1H") -> pd.DataFrame:
    tfs = [x for x in TF_ORDER if x in tfs]
    n = len(tfs)
    rows = []
    for sym, df in data.items():
        r = analyse_symbol(df, (data60 or {}).get(sym), (data1d or {}).get(sym), tfs, mom_tf)
        if r is None:
            continue
        vals = [r["sigs"][x] for x in tfs]
        score = sum(x or 0 for x in vals)
        valid = sum(x is not None for x in vals)
        if valid == 0:
            overall = "NO DATA"
        elif score == n:
            overall = "STRONG BUY"
        elif score == -n:
            overall = "STRONG SELL"
        elif score > 0 and score / n >= 0.6:
            overall = "BULLISH"
        elif score < 0 and -score / n >= 0.6:
            overall = "BEARISH"
        elif score == 0:
            overall = "NEUTRAL"
        else:
            overall = "MIXED"
        lt = r["last_time"]
        row = {"STOCK": sym, "PRICE": round(r["price"], 2),
               "CHANGE %": None if pd.isna(r["change"]) else round(r["change"], 2)}
        for x in TF_ORDER:   # unselected timeframes are shown in (brackets) and not counted
            lab = label(r["sigs"][x])
            row[x] = lab if x in tfs else f"({lab})"
        mom = r["mom"]
        direction = int(np.sign(score))
        row.update({
            "OVERALL": overall,
            "MOM": {1: "MOM UP", -1: "MOM DOWN", 0: "WEAK", None: "—"}[mom],
            "RSI": None if pd.isna(r["rsi"]) else round(r["rsi"], 1),
            "ADX": None if pd.isna(r["adx"]) else round(r["adx"], 1),
            "LAST SIGNAL": {1: "STRONG BUY", -1: "STRONG SELL", 0: "—"}[r["last_dir"]],
            "SIGNAL DATE": lt.strftime("%d-%m-%Y") if lt is not None else "—",
            "SIGNAL TIME": lt.strftime("%H:%M") if lt is not None else "—",
            "PREV SIGNAL": {1: "STRONG BUY", -1: "STRONG SELL", 0: "—"}[r["prev_dir"]],
            "PREV DATE": r["prev_time"].strftime("%d-%m-%Y %H:%M") if r["prev_time"] is not None else "—",
            "_flip": r["last_dir"] != 0 and r["prev_dir"] != 0 and r["last_dir"] != r["prev_dir"],
            "_score": score, "_strong": abs(score) == n and valid == n,
            "_mom_ok": direction != 0 and mom == direction,   # momentum agrees with trend

            "_ts": lt.timestamp() if lt is not None else 0,
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["_ts", "_score"], ascending=False).reset_index(drop=True)


def apply_filter(df, mode, flip_only=False, mom_only=False):
    if df.empty:
        return df
    if flip_only:   # last signal is the opposite colour of the signal before it
        df = df[df["_flip"]]
    if mom_only:    # trend aur momentum dono same direction mein
        df = df[df["_mom_ok"]]
    if mode == "ALL":
        return df
    if mode == "BUY ONLY":
        return df[df["_score"] > 0]
    if mode == "SELL ONLY":
        return df[df["_score"] < 0]
    return df[df["_strong"]]


def style(df):
    def cell(v):
        if isinstance(v, str) and v.startswith("("):      # timeframe not counted
            return "color:#6b7480"
        if v in ("BUY", "STRONG BUY", "BULLISH", "MOM UP"):
            return "background-color:#0f4b37;color:#00e68c"
        if v in ("SELL", "STRONG SELL", "BEARISH", "MOM DOWN"):
            return "background-color:#692329;color:#ff555f"
        if v == "WEAK":
            return "color:#c9a227"
        return ""

    def chg(v):
        if pd.isna(v):
            return ""
        return "color:#00e68c" if v > 0 else "color:#ff555f" if v < 0 else ""

    show = df.drop(columns=["_score", "_strong", "_ts", "_flip", "_mom_ok"])
    return (show.style
            .map(cell, subset=TF_ORDER + ["OVERALL", "MOM", "LAST SIGNAL", "PREV SIGNAL"])
            .map(chg, subset=["CHANGE %"])
            .format({"PRICE": "{:.2f}", "CHANGE %": "{:.2f}%", "RSI": "{:.1f}", "ADX": "{:.1f}"},
                    na_rep="—"))


# ---------------------------------------------------------------- UI
def run_app():
    import streamlit as st

    st.set_page_config(page_title="JIMM DASHBOARD", layout="wide")
    st.title("JIMM CLAUDE DASHBOARD")

    c0, c1, c2 = st.columns([1.3, 3, 1])
    universe = c0.radio("Stocks", ["NIFTY 50", "ALL F&O"], horizontal=True)
    mode = c1.radio("Dashboard Filter", ["ALL", "BUY ONLY", "SELL ONLY", "STRONG ONLY"], horizontal=True)
    if c2.button("🔄 Refresh"):
        st.cache_data.clear()
    tfs = st.multiselect("Timeframes jo count honge (sab agree = STRONG)", TF_ORDER,
                         default=["1H", "15M", "5M"])
    if not tfs:
        st.warning("Kam se kam ek timeframe chunein.")
        return
    tfs = [x for x in TF_ORDER if x in tfs]
    flip_only = st.checkbox("Sirf reversal signal: red ke baad green / green ke baad red", value=False)
    m1, m2 = st.columns([1, 3])
    mom_tf = m1.selectbox("Momentum timeframe", TF_ORDER, index=TF_ORDER.index("1H"))
    mom_only = m2.checkbox(f"Sirf momentum confirm wale (RSI {RSI_BULL}/{RSI_BEAR} + ADX > {ADX_MIN}, "
                           "trend ki direction mein)", value=False)

    @st.cache_data(ttl=3600, show_spinner=False)
    def fno_list():
        return load_fno_symbols()

    global SYMBOLS
    symbols = SYMBOLS
    if universe == "ALL F&O":
        fno = fno_list()
        if fno:
            symbols = fno
        else:
            st.warning("F&O list NSE se nahi mili. Neeche dekhein: fno_symbols.csv haath se rakhein. "
                       "Abhi NIFTY 50 dikha raha hoon.")
    SYMBOLS = symbols

    ttl = 300 if len(symbols) > 60 else 60

    @st.cache_data(ttl=ttl, show_spinner="Data load ho raha hai (F&O mein 3-5 minute lag sakte hain)...")
    def load_data(syms):
        return fetch_all(list(syms))

    @st.cache_data(ttl=ttl, show_spinner=False)
    def make_table(syms, tf_sel, m_tf):
        d5, d60, d1d = load_data(syms)
        return build_table(d5, d60, d1d, tf_sel, m_tf)

    syms_t = tuple(symbols)
    table = make_table(syms_t, tuple(tfs), mom_tf)
    d5all, d60, d1d = load_data(syms_t)
    if table.empty:
        st.warning("Data nahi mila.")
        return
    view = apply_filter(table, mode, flip_only, mom_only)
    if view.empty:
        st.info("NO MATCHING STOCKS")
    else:
        st.dataframe(style(view), use_container_width=True, height=900, hide_index=True)
    st.caption("Data cache 1-5 min. Source: Yahoo Finance via yfinance. "
               f"1H data: {len(d60)}/{len(symbols)}, 1D data: {len(d1d)}/{len(symbols)} stocks. "
               "(Bracket wale timeframe sirf dikhaye gaye hain, count nahi hue.)")

    with st.expander("🔍 Debug: compare with TradingView"):
        sym = st.selectbox("Stock", symbols, index=symbols.index("HINDALCO") if "HINDALCO" in symbols else 0)
        dtf = st.radio("Timeframe", ["1H", "90M", "4H", "1D"], horizontal=True)
        h = d1d.get(sym) if dtf == "1D" else d5all.get(sym) if dtf == "90M" else d60.get(sym)
        if not _ok(h):
            st.error(f"Is stock ka {dtf} data nahi mila.")
        else:
            c = h.dropna(subset=["High", "Low", "Close"])
            if dtf == "4H":
                c = make_4h(c)
            elif dtf == "90M":
                c = tf_bars(c, None, None, "90M")
            st.write(f"{dtf} candles: {len(c)} | last candle: {c.index[-1]} | SIGNAL: 1=green dots, -1=red dots, 0=flat")
            st.dataframe(signal_components(c).tail(6), use_container_width=True)


if __name__ == "__main__":
    run_app()
