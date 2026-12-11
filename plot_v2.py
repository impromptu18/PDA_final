#!/usr/bin/env python
"""plot_v2.py - tạo các hình cho báo cáo từ kết quả của compare_models.py (comparison_v2).

Thay cho plot_comparison.py / plot_additional.py / plot_results.py (các script cũ chỉ
biết 5 mô hình và trỏ cứng tới results/comparison).

Chạy (từ thư mục gốc của repo):
    python plot_v2.py --result_dir results/comparison_v2

Đọc:  <result_dir>/comparison_metrics.csv, comparison_predictions.csv
      <result_dir>/xai/permutation_importance_summary.csv   (nếu có)
Ghi:  <result_dir>/figures/*.png   (mỗi hình tự bỏ qua nếu thiếu dữ liệu)

Hình tạo ra:
  fig1_metrics_bar.png         MAE và RMSE của mọi mô hình (Bảng 4.3 dạng hình)
  fig2_zoom_2weeks.png         Thực tế và dự báo trong 2 tuần đầu của tập test
  fig3_rolling_mae.png         MAE trượt 7 ngày
  fig4_error_ecdf.png          Phân phối sai số tuyệt đối (đuôi sai số)
  fig5_worst_case.png          Quanh điểm sai số lớn nhất
  fig6_val_vs_test.png         Validation MSE và MAE test của các biến thể MED
  fig7_xai_groups.png          Permutation importance theo nhóm, 4 mô hình MED
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

PRED_LABEL = {
    "naive": "Naive", "snaive_24h": "Seasonal Naive 24 giờ", "snaive_7d": "Seasonal Naive 7 ngày",
    "arima": "ARIMA", "umidas": "U-MIDAS", "deepar": "DeepAR",
    "dlinear": "DLinear", "tft": "TFT", "patchtst": "PatchTST",
    "med": "MED gốc", "med_lag": "MED + lag", "med_cal": "MED + lịch",
    "med_callag": "MED + lag + lịch", "med_sn": "MED + dự báo mùa vụ (sn)",
    "med_sncal": "MED cải tiến (sncal)",
    "med_gate": "MED-Gate",
}
MODEL_LABEL = {
    "MED (author implementation)": "MED gốc",
    "MED + lagged load (lag)": "MED + lag",
    "MED + calendar features (cal)": "MED + lịch",
    "MED + lagged load + calendar (callag)": "MED + lag + lịch",
    "MED + seasonal forecasts (sn)": "MED + dự báo mùa vụ (sn)",
    "MED + seasonal forecasts + calendar (sncal)": "MED cải tiến (sncal)",
    "Naive": "Naive", "Seasonal Naive (24 h)": "Seasonal Naive 24 giờ",
    "Seasonal Naive (7 days)": "Seasonal Naive 7 ngày", "ARIMA": "ARIMA",
    "U-MIDAS (OLS)": "U-MIDAS", "DeepAR (Gaussian LSTM)": "DeepAR",
    "DLinear": "DLinear", "TFT": "TFT", "PatchTST": "PatchTST",
    "MED-Gate": "MED-Gate",
}
COLORS = {"med": "#e08a2c", "med_sncal": "#2a9d5c", "med_sn": "#5fb98a", "med_callag": "#8fcfb0",
          "med_lag": "#b9e0cb", "med_cal": "#b9e0cb", "umidas": "#3b6ea5", "deepar": "#7a5aa6",
          "snaive_24h": "#777777", "snaive_7d": "#aaaaaa", "arima": "#c0504d", "naive": "#bbbbbb", "med_gate": "#14683a",}
KEY_COLS = ["med", "med_sncal", "med_gate","umidas", "snaive_24h"]


def pretty(col):
    return PRED_LABEL.get(col, col)


def is_med(name):
    return name.startswith("MED")


def fmt_time(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.grid(True, linestyle="--", alpha=0.4)


def save(fig, path, dpi):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print("  đã lưu", path.name)


def fig_metrics_bar(metrics, out, dpi):
    d = metrics.copy()
    d["Tên"] = d["Model"].map(lambda m: MODEL_LABEL.get(m, m))
    d = d.sort_values("MAE", ascending=False)
    colors = [
        COLORS["med_gate"] if str(m).lower() == "med-gate"
        else "#2a9d5c" if "sncal" in str(m).lower()
        else "#e08a2c" if str(m).startswith("MED (author")
        else "#8fcfb0" if is_med(str(m))
        else "#9aa5b1"
        for m in d["Model"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(d) + 1.8), sharey=True)
    for ax, col in zip(axes, ["MAE", "RMSE"]):
        ax.barh(d["Tên"], d[col], color=colors)
        for y, v in enumerate(d[col]):
            ax.text(v, y, " {:,.0f}".format(v), va="center", fontsize=8)
        ax.set_xlabel(col + " (MW)")
        ax.set_xlim(0, d[col].max() * 1.15)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    axes[0].set_title("Sai số tuyệt đối trung bình (MAE)")
    axes[1].set_title("Căn sai số bình phương trung bình (RMSE)")
    save(fig, out / "fig1_metrics_bar.png", dpi)


def fig_zoom(pred, out, dpi, n=56):
    cols = [c for c in ["med", "med_gate", "med_sncal", "umidas"] if c in pred.columns]
    z = pred.head(n)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(z["timestamp"], z["actual"], color="black", lw=2, label="Thực tế")
    for c in cols:
        ax.plot(z["timestamp"], z[c], color=COLORS.get(c), lw=1.4, label=pretty(c))
    ax.set_title("Thực tế và dự báo trong 2 tuần đầu của tập kiểm tra")
    ax.set_xlabel("Thời điểm"); ax.set_ylabel("Tải điện (MW)")
    ax.legend(); fmt_time(ax)
    save(fig, out / "fig2_zoom_2weeks.png", dpi)


def fig_rolling(pred, out, dpi, window=28):
    cols = [c for c in KEY_COLS if c in pred.columns]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for c in cols:
        ae = (pred["actual"] - pred[c]).abs().rolling(window).mean()
        ax.plot(pred["timestamp"], ae, color=COLORS.get(c), lw=1.5, label=pretty(c))
    ax.set_title("MAE trượt (cửa sổ {} quan sát = 7 ngày)".format(window))
    ax.set_xlabel("Thời điểm"); ax.set_ylabel("MAE trượt (MW)")
    ax.legend(); fmt_time(ax)
    save(fig, out / "fig3_rolling_mae.png", dpi)


def fig_ecdf(pred, out, dpi):
    cols = [c for c in KEY_COLS if c in pred.columns]
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in cols:
        e = np.sort((pred["actual"] - pred[c]).abs().to_numpy())
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=COLORS.get(c), lw=1.8,
                label="{} (P95 = {:,.0f}; max = {:,.0f})".format(pretty(c), np.quantile(e, .95), e.max()))
    ax.set_xlabel("Sai số tuyệt đối (MW)"); ax.set_ylabel("Tỷ lệ tích lũy")
    ax.set_title("Phân phối sai số tuyệt đối trên tập kiểm tra")
    ax.legend(loc="lower right", fontsize=8); ax.grid(True, linestyle="--", alpha=0.4)
    save(fig, out / "fig4_error_ecdf.png", dpi)


def fig_worst(pred, out, dpi, half=14):
    # Ưu tiên tìm điểm sai số lớn nhất của Gate
    # Nếu không có Gate thì sử dụng SNCal
    if "med_gate" in pred.columns:
        ref_col = "med_gate"
    elif "med_sncal" in pred.columns:
        ref_col = "med_sncal"
    else:
        print("  (bỏ qua fig5: thiếu med_gate và med_sncal)")
        return

    err = (pred["actual"] - pred[ref_col]).abs().to_numpy()
    pos = int(np.argmax(err))

    lo = max(0, pos - half)
    hi = min(len(pred), pos + half + 1)
    z = pred.iloc[lo:hi]

    fig, ax = plt.subplots(figsize=(12, 4.8))

    ax.plot(
        z["timestamp"], z["actual"],
        color="black", lw=2, marker="o", ms=3,
        label="Thực tế"
    )

    for c in ["med", "med_sncal", "med_gate", "snaive_24h"]:
        if c in pred.columns:
            ax.plot(
                z["timestamp"], z[c],
                color=COLORS.get(c),
                lw=1.4, marker=".",
                label=pretty(c)
            )

    ax.axvline(
        pred["timestamp"].iloc[pos],
        color="red", ls=":", lw=1
    )

    ax.set_title(
        "Quanh điểm sai số lớn nhất của {} ({})".format(
            pretty(ref_col),
            pred["timestamp"].iloc[pos].strftime("%d/%m/%Y %H:%M")
        )
    )

    ax.set_xlabel("Thời điểm")
    ax.set_ylabel("Tải điện (MW)")
    ax.legend()
    fmt_time(ax)

    save(fig, out / "fig5_worst_case.png", dpi)


def fig_val_test(metrics, out, dpi):
    if "ValTargetMSE" not in metrics.columns:
        print("  (bỏ qua fig6: thiếu cột ValTargetMSE)")
        return
    d = metrics[metrics["Model"].map(is_med) & metrics["ValTargetMSE"].notna()]
    if len(d) < 3:
        print("  (bỏ qua fig6: ít hơn 3 biến thể MED có ValTargetMSE)")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(d["ValTargetMSE"], d["MAE"], s=70, color="#2a9d5c")
    for _, r in d.iterrows():
        ax.annotate(MODEL_LABEL.get(r["Model"], r["Model"]), (r["ValTargetMSE"], r["MAE"]),
                    textcoords="offset points", xytext=(6, 5), fontsize=8)
    ax.set_xlabel("MSE mục tiêu trên validation (thang chuẩn hóa)")
    ax.set_ylabel("MAE trên tập kiểm tra (MW)")
    ax.set_title("Thứ hạng trên validation và trên tập kiểm tra")
    ax.grid(True, linestyle="--", alpha=0.4)
    save(fig, out / "fig6_val_vs_test.png", dpi)

GROUP_LABELS = {
    "Weather": "Thời tiết",
    "History": "Lịch sử tải điện",
    "Calendar (hour, weekday)": "Lịch (giờ, thứ)",
    "Seasonality (yesterday, last week)": "Đặc trưng mùa vụ (hôm qua, tuần trước)"
}

def fig_xai(xai_csv, out, dpi):
    if not xai_csv.exists():
        print("  (bỏ qua fig7: chưa có {})".format(xai_csv))
        return
    d = pd.read_csv(xai_csv)

    # Chuẩn hóa tên nhóm để MED, SNCal và Gate được so sánh đúng
    d["Nhóm_vẽ"] = d["Nhóm"].replace(GROUP_LABELS)

    order = [
        v for v in ["med", "sncal", "gate", "callag", "sn", "snev"]
        if v in set(d["Biến thể"])
    ]

    groups = list(dict.fromkeys(d["Nhóm_vẽ"]))
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(1, len(order))
    for i, v in enumerate(order):
        sub = (
            d[d["Biến thể"] == v]
            .groupby("Nhóm_vẽ")["MAE_tăng_thêm_MW"]
            .mean()
        )       
        vals = [sub.get(g, np.nan) for g in groups]
        ax.bar(np.arange(len(groups)) + i * width, vals, width,
               label=pretty("med" if v == "med" else "med_" + v), color=COLORS.get("med" if v == "med" else "med_" + v))
    ax.set_xticks(np.arange(len(groups)) + width * (len(order) - 1) / 2)
    ax.set_xticklabels([g.replace(" (", "\n(") for g in groups], fontsize=8)
    ax.set_ylabel("MAE tăng thêm khi xáo trộn nhóm (MW)")
    ax.set_title("Permutation importance theo nhóm đặc trưng")
    ax.legend(fontsize=8); ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    save(fig, out / "fig7_xai_groups.png", dpi)


def main():
    ap = argparse.ArgumentParser(description="Vẽ hình báo cáo từ kết quả comparison_v2")
    ap.add_argument("--result_dir", default="results/comparison_v2")
    ap.add_argument("--out_dir", default=None, help="Mặc định: <result_dir>/figures")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    rd = Path(a.result_dir)
    out = Path(a.out_dir) if a.out_dir else rd / "figures"
    out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(rd / "comparison_metrics.csv")
    pred = pd.read_csv(rd / "comparison_predictions.csv", parse_dates=["timestamp"])
    pred = pred.sort_values("timestamp").reset_index(drop=True)
    print("Mô hình trong bảng:", len(metrics), "| dòng dự báo:", len(pred))

    fig_metrics_bar(metrics, out, a.dpi)
    fig_zoom(pred, out, a.dpi)
    fig_rolling(pred, out, a.dpi)
    fig_ecdf(pred, out, a.dpi)
    fig_worst(pred, out, a.dpi)
    fig_val_test(metrics, out, a.dpi)
    fig_xai(rd / "xai" / "permutation_importance_summary.csv", out, a.dpi)
    print("Xong. Hình ở:", out)


if __name__ == "__main__":
    main()
