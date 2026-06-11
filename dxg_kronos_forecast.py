"""
=============================================================
  VN Stock Forecast with Kronos AI
  - Lấy data OHLCV từ vnstock (HOSE/HNX)
  - Chạy dự báo bằng Kronos foundation model
  - Post-process theo quy tắc VN: biên độ ±7%, tick size
  - Vẽ biểu đồ nến + dự báo
=============================================================

SETUP (chạy 1 lần trước):
  pip install vnstock torch mplfinance pandas matplotlib
  git clone https://github.com/shiyu-coder/Kronos.git
  cd Kronos && pip install -r requirements.txt

Sau đó copy file này vào thư mục Kronos/ và chạy:
  python dxg_kronos_forecast.py
=============================================================
"""

import sys
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import mplfinance as mpf
from datetime import date, datetime, timedelta

warnings.filterwarnings("ignore")

# ── Cấu hình ──────────────────────────────────────────────
SYMBOL         = "CEO"        # Mã cổ phiếu (HOSE/HNX/UPCOM)
COST_BASIS     = 16.2         # Giá vốn (cùng đơn vị với vnstock: nghìn VNĐ)
LOOKBACK       = 400          # Context feed vào Kronos (≤512 với base/small; ≤2048 với mini)
PRED_LEN       = 15           # Số phiên muốn dự báo (trading days)
MODEL_NAME     = "Kronos-base"  # "Kronos-mini" | "Kronos-small" | "Kronos-base"
DEVICE         = None         # None = tự nhận cuda/mps/cpu; hoặc "cpu" / "cuda:0"
DATA_SOURCE    = "VCI"        # "VCI" hoặc "TCBS"
PRICE_BAND     = 0.07         # Biên độ ±7% (HOSE/HNX); UPCOM thường 0.10
APPLY_VN_RULES = True         # Clamp biên độ + làm tròn tick size sau dự báo
RUN_HOLDOUT    = True         # Kiểm tra độ chính xác trên PRED_LEN phiên gần nhất (walk-forward)

# ── Tham số sampling Kronos (probabilistic forecast) ──────
# T thấp hơn → ổn định hơn; sample_count cao → ensemble nhiều đường dự báo
TEMPERATURE    = 0.9          # 0.8–1.0: ổn định; >1.0: đa dạng hơn
TOP_K          = 0            # 0 = tắt; thử 50 để lọc outlier
TOP_P          = 0.85         # nucleus sampling (repo mặc định 0.9)
SAMPLE_COUNT   = 5            # trung bình N lần sample (repo gợi ý 3–5)
CLIP_NORM      = 5            # clip z-score input (tham số KronosPredictor)

# Cặp model ↔ tokenizer (theo README Kronos — không trộn lẫn)
MODEL_PRESETS = {
    "Kronos-mini":  ("NeoQuasar/Kronos-Tokenizer-2k",   2048),
    "Kronos-small": ("NeoQuasar/Kronos-Tokenizer-base", 512),
    "Kronos-base":  ("NeoQuasar/Kronos-Tokenizer-base", 512),
}
# ──────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════
#  Quy tắc thị trường VN (biên độ, tick size, ngày giao dịch)
# ══════════════════════════════════════════════════════════

def _vn_holidays(years: range) -> set[date]:
    """Ngày nghỉ giao dịch HOSE/HNX (cập nhật theo năm)."""
    holidays: set[date] = set()
    tet_ranges = {
        2025: ("2025-01-27", "2025-02-03"),
        2026: ("2026-02-16", "2026-02-22"),
        2027: ("2027-02-05", "2027-02-11"),
    }
    fixed_md = [(4, 30), (5, 1), (9, 2)]

    for year in years:
        if year in tet_ranges:
            start = pd.to_datetime(tet_ranges[year][0]).date()
            end   = pd.to_datetime(tet_ranges[year][1]).date()
            d = start
            while d <= end:
                holidays.add(d)
                d += timedelta(days=1)
        for month, day in fixed_md:
            holidays.add(date(year, month, day))
    return holidays


def is_trading_day(d: datetime, holidays: set[date]) -> bool:
    return d.weekday() < 5 and d.date() not in holidays


def next_trading_dates(last_date: datetime, count: int) -> list[datetime]:
    """Sinh `count` ngày giao dịch tiếp theo (bỏ T7/CN + ngày lễ VN)."""
    years = range(last_date.year, last_date.year + 3)
    holidays = _vn_holidays(years)
    dates: list[datetime] = []
    d = pd.to_datetime(last_date)
    while len(dates) < count:
        d = d + timedelta(days=1)
        if is_trading_day(d, holidays):
            dates.append(d.to_pydatetime() if hasattr(d, "to_pydatetime") else d)
    return dates


def vn_tick_size(price_thousands: float) -> float:
    """Bước giá HOSE theo đơn vị nghìn VNĐ (vnstock)."""
    price_vnd = price_thousands * 1000
    if price_vnd < 10_000:
        return 0.01
    if price_vnd < 50_000:
        return 0.05
    return 0.10


def round_vn_price(price: float) -> float:
    tick = vn_tick_size(price)
    return round(round(price / tick) * tick, 4)


def _normalize_ohlc_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]
    return out


def _fix_ohlc_row(o: float, h: float, l: float, c: float,
                  floor: float, ceiling: float) -> tuple[float, float, float, float]:
    o = float(np.clip(o, floor, ceiling))
    c = float(np.clip(c, floor, ceiling))
    h = float(np.clip(max(h, o, c), floor, ceiling))
    l = float(np.clip(min(l, o, c), floor, ceiling))
    return o, h, l, c


def apply_vn_price_band(pred_df: pd.DataFrame, ref_close: float,
                        band: float = PRICE_BAND) -> pd.DataFrame:
    """Clamp OHLC theo biên độ ±band so với giá tham chiếu từng phiên."""
    out = _normalize_ohlc_columns(pred_df)
    ref = ref_close

    for i in range(len(out)):
        ceiling = ref * (1 + band)
        floor   = ref * (1 - band)
        o = out.iloc[i]["open"]
        h = out.iloc[i]["high"]
        l = out.iloc[i]["low"]
        c = out.iloc[i]["close"]
        o, h, l, c = _fix_ohlc_row(o, h, l, c, floor, ceiling)
        o, h, l, c = map(round_vn_price, (o, h, l, c))
        o, h, l, c = _fix_ohlc_row(o, h, l, c, floor, ceiling)
        out.iloc[i, out.columns.get_loc("open")]  = o
        out.iloc[i, out.columns.get_loc("high")]  = h
        out.iloc[i, out.columns.get_loc("low")]   = l
        out.iloc[i, out.columns.get_loc("close")] = c
        ref = c

    return out


def postprocess_prediction(pred_df: pd.DataFrame, ref_close: float) -> pd.DataFrame:
    """Chuẩn hóa dự báo theo quy tắc sàn VN."""
    out = _normalize_ohlc_columns(pred_df)
    if APPLY_VN_RULES:
        out = apply_vn_price_band(out, ref_close)
        print(f"    ✓ Đã áp dụng biên độ ±{PRICE_BAND * 100:.0f}% + làm tròn tick size HOSE")
    return out


def resolve_device() -> str:
    """Tự nhận GPU/MPS nếu DEVICE=None (giống KronosPredictor)."""
    if DEVICE is not None:
        return DEVICE
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def get_model_config() -> tuple[str, str, int]:
    """Trả về (model_id, tokenizer_id, max_context) theo MODEL_NAME."""
    if MODEL_NAME not in MODEL_PRESETS:
        print(f"⚠️  MODEL_NAME '{MODEL_NAME}' không có trong MODEL_PRESETS, dùng Kronos-small.")
        name = "Kronos-small"
    else:
        name = MODEL_NAME
    tokenizer_id, max_ctx = MODEL_PRESETS[name]
    return f"NeoQuasar/{name}", tokenizer_id, max_ctx


def prepare_kronos_df(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn bị DataFrame đúng format Kronos (theo examples/prediction_cn_markets_day.py)."""
    out = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Sửa open lỗi (0/NaN) — model rất nhạy với open
    if "open" in out.columns:
        bad_open = (out["open"] == 0) | out["open"].isna()
        if bad_open.any():
            out.loc[bad_open, "open"] = out["close"].shift(1)
            out["open"].fillna(out["close"], inplace=True)

    if "volume" not in out.columns:
        out["volume"] = 0.0

    # amount giúp model hiểu thanh khoản (Kronos dùng 6 features)
    if "amount" not in out.columns:
        out["amount"] = out["close"] * out["volume"]
    else:
        out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
        if out["amount"].isna().all() or (out["amount"] == 0).all():
            out["amount"] = out["close"] * out["volume"]

    out = out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return out


def kronos_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = ["open", "high", "low", "close", "volume", "amount"]
    return [c for c in cols if c in df.columns]


# ══════════════════════════════════════════════════════════
#  BƯỚC 1: Lấy dữ liệu OHLCV từ vnstock
# ══════════════════════════════════════════════════════════

def fetch_ohlcv(symbol: str, lookback_days: int = 400) -> pd.DataFrame:
    """Lấy data OHLCV từ vnstock cho mã cổ phiếu Việt Nam."""
    try:
        from vnstock.api.quote import Quote
    except ImportError:
        print("❌  vnstock chưa được cài. Chạy: pip install vnstock -U")
        sys.exit(1)

    end_date   = datetime.today().strftime("%Y-%m-%d")
    # Lấy nhiều hơn để đảm bảo đủ lookback sau khi lọc ngày nghỉ
    start_date = (datetime.today() - timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")

    print(f"📥  Đang tải data {symbol} từ {start_date} đến {end_date} (nguồn: {DATA_SOURCE})...")

    q = Quote(symbol=symbol, source=DATA_SOURCE)
    df = q.history(start=start_date, end=end_date, interval="1D")

    # Chuẩn hoá tên cột
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={"time": "timestamps"})
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values("timestamps").reset_index(drop=True)

    cols_needed = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    df = df[[c for c in cols_needed if c in df.columns]]
    df = prepare_kronos_df(df)

    # vnstock VCI trả đơn vị nghìn VNĐ (15.35 = 15,350 đ)
    print(f"✅  Tải xong {len(df)} phiên. Giá close mới nhất: {df['close'].iloc[-1]:.2f}")
    return df


# ══════════════════════════════════════════════════════════
#  BƯỚC 2: Load Kronos model
# ══════════════════════════════════════════════════════════

def load_kronos():
    """Load Kronos tokenizer + model từ HuggingFace."""
    # Kronos dùng custom class, cần import từ thư mục repo
    try:
        from model import Kronos, KronosTokenizer, KronosPredictor
    except ImportError:
        print("❌  Không tìm thấy module 'model' của Kronos.")
        print("    Hãy đảm bảo bạn đang chạy file này từ trong thư mục Kronos/")
        print("    git clone https://github.com/shiyu-coder/Kronos.git")
        print("    cd Kronos && python dxg_kronos_forecast.py")
        sys.exit(1)

    model_hf_id, tokenizer_id, max_context = get_model_config()
    device = resolve_device()
    effective_lookback = min(LOOKBACK, max_context)

    print(f"\n🤖  Đang load model {model_hf_id}...")
    print(f"    Tokenizer: {tokenizer_id}")
    print(f"    Sampling: T={TEMPERATURE}, top_p={TOP_P}, top_k={TOP_K}, samples={SAMPLE_COUNT}")
    print("    (Lần đầu sẽ download từ HuggingFace, có thể mất vài phút...)\n")

    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
    model     = Kronos.from_pretrained(model_hf_id)
    model.eval()

    predictor = KronosPredictor(
        model, tokenizer, device=device, max_context=max_context, clip=CLIP_NORM,
    )

    print(f"✅  Load xong! Device: {device}, max_context: {max_context}, lookback: {effective_lookback}")
    return predictor


# ══════════════════════════════════════════════════════════
#  BƯỚC 3: Chạy dự báo
# ══════════════════════════════════════════════════════════

def _predict_raw(predictor, df_ctx: pd.DataFrame, y_timestamp: pd.Series) -> pd.DataFrame:
    """Gọi Kronos predict với đủ 6 features + tham số sampling."""
    x_df = df_ctx[kronos_feature_cols(df_ctx)]
    x_timestamp = df_ctx["timestamps"]
    pred_len = len(y_timestamp)

    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        sample_count=SAMPLE_COUNT,
        verbose=True,
    )
    pred_df.index = y_timestamp.values
    return pred_df


def run_holdout_validation(predictor, df: pd.DataFrame) -> None:
    """
    Walk-forward holdout: dùng data đến T-PRED_LEN để dự báo PRED_LEN phiên,
    so sánh với thực tế (kỹ thuật từ webui Kronos).
    """
    need = LOOKBACK + PRED_LEN + 5
    if len(df) < need:
        print(f"\n⚠️  Không đủ data cho holdout (cần ≥{need} phiên, có {len(df)}). Bỏ qua.")
        return

    hist = df.iloc[:-(PRED_LEN)].reset_index(drop=True)
    actual = df.iloc[-(PRED_LEN):].reset_index(drop=True)

    df_ctx = hist.tail(LOOKBACK).reset_index(drop=True)
    y_timestamp = pd.Series(actual["timestamps"].values)

    print(f"\n📐  Holdout validation ({PRED_LEN} phiên gần nhất)...")
    pred_raw = _predict_raw(predictor, df_ctx, y_timestamp)
    ref_close = float(df_ctx["close"].iloc[-1])
    pred = postprocess_prediction(pred_raw, ref_close)

    pred_c = pred["close"].values
    act_c  = actual["close"].values
    mae    = np.mean(np.abs(pred_c - act_c))
    mape   = np.mean(np.abs(pred_c - act_c) / act_c) * 100
    # Hướng đúng: dự báo tăng/giảm so với ref
    pred_dir = np.sign(np.diff(np.concatenate([[ref_close], pred_c])))
    act_dir  = np.sign(np.diff(np.concatenate([[ref_close], act_c])))
    dir_acc  = np.mean(pred_dir == act_dir) * 100

    print(f"    MAE close:      {mae:.3f} (nghìn VNĐ)")
    print(f"    MAPE close:     {mape:.1f}%")
    print(f"    Hướng đúng:     {dir_acc:.0f}% ({PRED_LEN} phiên)")


def run_forecast(predictor, df: pd.DataFrame) -> pd.DataFrame:
    """Feed data vào Kronos và lấy kết quả dự báo."""
    df_ctx = df.tail(LOOKBACK).reset_index(drop=True)

    last_date = df_ctx["timestamps"].iloc[-1]
    future_dates = next_trading_dates(last_date, PRED_LEN)
    y_timestamp = pd.Series(future_dates)

    print(f"\n🔮  Đang dự báo {PRED_LEN} phiên tiếp theo...")
    print(f"    Từ {y_timestamp.iloc[0].strftime('%d/%m/%Y')} "
          f"đến {y_timestamp.iloc[-1].strftime('%d/%m/%Y')}")

    pred_df = _predict_raw(predictor, df_ctx, y_timestamp)
    ref_close = float(df_ctx["close"].iloc[-1])
    pred_df = postprocess_prediction(pred_df, ref_close)
    print("✅  Dự báo xong!")
    return pred_df


# ══════════════════════════════════════════════════════════
#  BƯỚC 4: Vẽ biểu đồ
# ══════════════════════════════════════════════════════════

def plot_result(df: pd.DataFrame, pred_df: pd.DataFrame):
    """Vẽ biểu đồ nến lịch sử + dự báo Kronos."""
    # Chuẩn bị data lịch sử (60 phiên gần nhất)
    hist = df.tail(60).copy()
    hist = hist.set_index("timestamps")
    hist.index = pd.to_datetime(hist.index)
    hist.columns = [c.capitalize() for c in hist.columns]

    # Chuẩn bị data dự báo
    pred = pred_df.copy()
    pred.index = pd.to_datetime(pred.index)
    pred.columns = [c.capitalize() for c in pred.columns]

    # ── Plot chính ──
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9),
        gridspec_kw={"height_ratios": [3, 1]},
        facecolor="#0d1117"
    )

    # Màu sắc
    COLOR_UP    = "#26a69a"
    COLOR_DOWN  = "#ef5350"
    COLOR_PRED  = "#ffeb3b"
    COLOR_COST  = "#ff7043"
    COLOR_VOL   = "#42a5f5"
    BG          = "#0d1117"
    TEXT        = "#e0e0e0"

    ax1.set_facecolor(BG)
    ax2.set_facecolor(BG)

    # Vẽ nến lịch sử
    for i, (idx, row) in enumerate(hist.iterrows()):
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        color = COLOR_UP if c >= o else COLOR_DOWN
        ax1.plot([i, i], [l, h], color=color, linewidth=0.8, alpha=0.9)
        ax1.bar(i, abs(c - o), bottom=min(o, c), color=color,
                width=0.6, alpha=0.9, linewidth=0)

    n_hist = len(hist)

    # Vẽ nến dự báo
    for j, (idx, row) in enumerate(pred.iterrows()):
        o = row["Open"]
        h = row["High"]
        l = row["Low"]
        c = row["Close"]
        x = n_hist + j
        color = COLOR_PRED
        ax1.plot([x, x], [l, h], color=color, linewidth=0.8, alpha=0.8, linestyle="--")
        ax1.bar(x, abs(c - o) if abs(c - o) > 0.001 else 0.05,
                bottom=min(o, c), color=color, width=0.6, alpha=0.5, linewidth=0)

    # Đường nối lịch sử → dự báo
    last_close = hist["Close"].iloc[-1]
    first_pred_close = pred["Close"].iloc[0] if "Close" in pred.columns else last_close
    ax1.plot([n_hist - 1, n_hist], [last_close, first_pred_close],
             color=COLOR_PRED, linewidth=1.5, linestyle="--", alpha=0.7)

    # MA9, MA20 trên data lịch sử
    closes = hist["Close"].values
    ma9  = pd.Series(closes).rolling(9).mean().values
    ma20 = pd.Series(closes).rolling(20).mean().values
    x_idx = np.arange(n_hist)
    ax1.plot(x_idx, ma9,  color="#80cbc4", linewidth=1.2, label="MA9",  alpha=0.9)
    ax1.plot(x_idx, ma20, color="#ffb74d", linewidth=1.2, label="MA20", alpha=0.9)

    # Đường giá vốn
    total_width = n_hist + PRED_LEN
    ax1.axhline(COST_BASIS, color=COLOR_COST, linewidth=1.2, linestyle="-.",
                alpha=0.8, label=f"Giá vốn ({COST_BASIS})")

    # Vùng dự báo
    ax1.axvspan(n_hist - 0.5, total_width - 0.5, alpha=0.05, color=COLOR_PRED)

    # Annotation giá dự báo cuối
    pred_close_last = pred["Close"].iloc[-1] if "Close" in pred.columns else None
    if pred_close_last:
        pct = (pred_close_last - last_close) / last_close * 100
        sign = "+" if pct >= 0 else ""
        ax1.annotate(
            f"Dự báo: {pred_close_last:.2f}\n({sign}{pct:.1f}%)",
            xy=(total_width - 1, pred_close_last),
            xytext=(total_width - 3, pred_close_last + (pred_close_last * 0.02)),
            color=COLOR_PRED, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=COLOR_PRED, lw=1),
        )

    # Nhãn trục X
    all_dates = list(hist.index) + list(pred.index)
    tick_step = max(1, len(all_dates) // 10)
    tick_pos   = list(range(0, len(all_dates), tick_step))
    tick_labels = [all_dates[i].strftime("%d/%m") for i in tick_pos]
    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_labels, color=TEXT, fontsize=8, rotation=30)

    ax1.tick_params(colors=TEXT)
    ax1.yaxis.tick_right()
    ax1.spines[:].set_color("#2a2a2a")
    ax1.legend(loc="upper left", facecolor="#1a1a2e", edgecolor="#444",
               labelcolor=TEXT, fontsize=9)
    ax1.set_title(f"  {SYMBOL}  |  Kronos AI Forecast  |  {PRED_LEN} phiên tới",
                  color=TEXT, fontsize=13, fontweight="bold", pad=12, loc="left")
    ax1.set_ylabel("Giá (nghìn VNĐ)", color=TEXT, fontsize=9)
    ax1.yaxis.set_label_position("right")

    # Text vùng dự báo
    ax1.text(n_hist + PRED_LEN / 2 - 0.5, ax1.get_ylim()[1] * 0.99,
             "◀ KRONOS FORECAST ▶",
             color=COLOR_PRED, fontsize=8, ha="center", va="top", alpha=0.7)

    # ── Volume ──
    if "Volume" in hist.columns:
        vols  = hist["Volume"].values
        v_colors = [COLOR_UP if hist["Close"].iloc[i] >= hist["Open"].iloc[i]
                    else COLOR_DOWN for i in range(n_hist)]
        ax2.bar(x_idx, vols, color=v_colors, width=0.6, alpha=0.8)
        ax2.set_xlim(ax1.get_xlim())
        ax2.set_xticks([])
        ax2.tick_params(colors=TEXT, labelsize=8)
        ax2.yaxis.tick_right()
        ax2.spines[:].set_color("#2a2a2a")
        ax2.set_ylabel("Volume", color=TEXT, fontsize=9)
        ax2.yaxis.set_label_position("right")
        ax2.set_facecolor(BG)

    fig.patch.set_facecolor(BG)
    plt.tight_layout(h_pad=0.5)

    output_file = f"{SYMBOL}_kronos_forecast.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    print(f"\n📊  Biểu đồ đã lưu: {output_file}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  BƯỚC 5: In bảng tóm tắt dự báo
# ══════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame, pred_df: pd.DataFrame):
    current_price = float(df["close"].iloc[-1])
    pred = _normalize_ohlc_columns(pred_df)
    band_pct = PRICE_BAND * 100

    print("\n" + "═" * 68)
    print(f"  KRONOS FORECAST — {SYMBOL}")
    if APPLY_VN_RULES:
        print(f"  (đã áp dụng biên độ ±{band_pct:.0f}% / phiên, tick size HOSE)")
    print("═" * 68)
    print(f"  {'Ngày':<12} {'Open':>7} {'High':>7} {'Low':>7} {'Close':>7}  {'%/phiên':>7}  {'Tích lũy':>8}")
    print("  " + "─" * 64)

    ref = current_price
    for idx, row in pred.iterrows():
        date_str = pd.to_datetime(idx).strftime("%d/%m/%Y")
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        pct_session = (c - ref) / ref * 100
        pct_total   = (c - current_price) / current_price * 100
        flag = "🟢" if pct_session > 0 else ("🔴" if pct_session < 0 else "⚪")
        print(
            f"  {date_str:<12} {o:>7.2f} {h:>7.2f} {l:>7.2f} {c:>7.2f}  "
            f"{flag} {pct_session:+.1f}%  {pct_total:+.1f}%"
        )
        ref = c

    print("─" * 68)
    if "close" in pred.columns:
        last_pred = pred["close"].iloc[-1]
        diff_vs_cost = (last_pred - COST_BASIS) / COST_BASIS * 100
        print(f"  Giá hiện tại (close):  {current_price:.2f}")
        print(f"  Giá vốn của bạn:       {COST_BASIS:.2f}")
        print(f"  Dự báo close cuối kỳ:  {last_pred:.2f}")
        print(f"  So với giá vốn:        {diff_vs_cost:+.1f}%")
        if last_pred > COST_BASIS:
            print(f"\n  ✅  Dự báo: {SYMBOL} vẫn TRÊN giá vốn sau {PRED_LEN} phiên")
        else:
            print(f"\n  ⚠️   Dự báo: {SYMBOL} CÓ THỂ VỀ DƯỚI giá vốn — cần theo dõi sát")
    print("═" * 68)
    print("  ⚠️  Lưu ý: Đây là mô hình AI thực nghiệm, KHÔNG phải")
    print("     khuyến nghị đầu tư. Luôn kết hợp với phân tích TA.")
    print("═" * 68 + "\n")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print(f"  🚀  {SYMBOL} × Kronos AI — Stock Forecast Pipeline")
    print("=" * 55)

    # 1. Lấy data
    df = fetch_ohlcv(SYMBOL, lookback_days=LOOKBACK + 100)

    # 2. Load model
    predictor = load_kronos()

    # 2b. Holdout validation (tùy chọn — đo độ tin cậy trước khi tin dự báo tương lai)
    if RUN_HOLDOUT:
        run_holdout_validation(predictor, df)

    # 3. Dự báo
    pred_df = run_forecast(predictor, df)

    # 4. In bảng kết quả
    print_summary(df, pred_df)

    # 5. Vẽ biểu đồ
    plot_result(df, pred_df)


if __name__ == "__main__":
    main()
