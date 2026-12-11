"""run_exp2.py - chạy MỘT cấu hình MED, MỘT seed, theo ĐÚNG quy trình của báo cáo.

Quy trình (giống compare_models.py, nơi tạo Bảng 4.3):
  1) Tách 20% cuối của tập train làm validation (theo thời gian), chọn epoch tốt nhất
     bằng MSE mục tiêu trên validation + early stopping (patience 10).
  2) Khởi tạo mô hình mới, huấn luyện lại trên toàn bộ tập train với số epoch đã chọn.
  3) Đánh giá một lần trên tập test.

Đặt file cạnh compare_models.py (thư mục gốc của repo). Ví dụ:
    python run_exp2.py --variant med --seed 0
    python run_exp2.py --variant nomfa --seed 1 --epoch 2     # chạy thử nhanh

Variant:
    med      : cấu hình gốc (MFA, alpha = 0.3 theo YAML)
    alpha01  : alpha = 0.1  (giá trị tốt nhất trên validation trong báo cáo)
    nomfa    : bỏ MFA (nối trạng thái ẩn + lớp tuyến tính)
    alpha0   : alpha = 0 (không học đa nhiệm, tương đương MESD)
    cal      : cấu hình gốc + đặc trưng lịch (giờ, thứ) cho chuỗi mục tiêu
    lag      : cấu hình gốc + tải điện cùng giờ hôm qua (trễ 4) và tuần trước (trễ 28)
    callag   : lag + đặc trưng lịch (cải tiến kết hợp)

Kết quả: <out>/<variant>_s<seed>.json và .npy (dự báo trên thang đo gốc).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from args_parser import _load_yaml, _process_includes, _merge_into_namespace  # noqa: E402
from data_processor import DataProcessor  # noqa: E402
from models.med_model import MEDModel  # noqa: E402
from compare_models import (  # noqa: E402
    set_seed,
    fit_med_same_validation,
    fit_med_full_train,
    count_parameters,
    regression_metrics,
)
import pandas as pd
from utils import create_dataset_two_freq
CONFIG = "configs/2_elec/med.yaml"


def load_args(cfg=CONFIG):
    p = Path(cfg).resolve()
    ns = argparse.Namespace()
    _merge_into_namespace(ns, _process_includes(_load_yaml(p), p.parent))
    ns.verbose = 0
    return ns

def save_gate_xai_artifacts(w, train_data, test_data, out_dir):
    """
    Lưu checkpoint và dữ liệu đầu vào để explain_variant.py
    có thể chạy Permutation Importance, Occlusion và SHAP.
    """

    train_a, train_t = train_data
    test_a, test_t = test_data

    key_idx = train_t.columns.get_loc(w.key_var)

    # --------------------------------------------------
    # 1. Tạo cửa sổ dữ liệu train đã chuẩn hóa
    # --------------------------------------------------
    a_train_scaled = w.scaler_a.transform(train_a)
    t_train_scaled = w.scaler_t.transform(train_t)

    X_t_train, X_a_train, _, _ = create_dataset_two_freq(
        [a_train_scaled, t_train_scaled],
        freq_r=w.freq_ratio,
        input_steps=w.t_enc_steps,
        t_output_steps=w.t_out_steps,
        a_output_steps=w.a_out_steps,
        target_idx=key_idx,
    )

    # --------------------------------------------------
    # 2. Tạo cửa sổ dữ liệu test
    # Giữ lại các quan sát cuối của train làm ngữ cảnh
    # --------------------------------------------------
    a_context = pd.concat([
        train_a.tail(w.a_enc_steps),
        test_a
    ])

    t_context = pd.concat([
        train_t.tail(w.t_enc_steps),
        test_t
    ])

    a_context_scaled = w.scaler_a.transform(a_context)
    t_context_scaled = w.scaler_t.transform(t_context)

    X_t_test, X_a_test, y_test, _ = create_dataset_two_freq(
        [a_context_scaled, t_context_scaled],
        freq_r=w.freq_ratio,
        input_steps=w.t_enc_steps,
        t_output_steps=w.t_out_steps,
        a_output_steps=w.a_out_steps,
        target_idx=key_idx,
    )

    # Ép kiểu và kiểm tra số lượng mẫu
    X_t_train = np.asarray(X_t_train, dtype=np.float32)
    X_a_train = np.asarray(X_a_train, dtype=np.float32)
    X_t_test = np.asarray(X_t_test, dtype=np.float32)
    X_a_test = np.asarray(X_a_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32).reshape(-1)

    if len(X_t_test) != len(test_t) or len(y_test) != len(test_t):
        raise ValueError(
            "XAI test windows không khớp số dòng test: "
            "X_t={}, y={}, test={}".format(
                len(X_t_test), len(y_test), len(test_t)
            )
        )

    # --------------------------------------------------
    # 3. Lưu trọng số MED-Gate
    # --------------------------------------------------
    state = {
        name: value.detach().cpu()
        for name, value in w.model.state_dict().items()
    }

    torch.save(
        state,
        out_dir / "med_gate_model_state_dict.pth"
    )

    # --------------------------------------------------
    # 4. Lưu dữ liệu đầu vào cho XAI
    # --------------------------------------------------
    np.savez_compressed(
        out_dir / "med_gate_xai_data.npz",

        X_t_train=X_t_train,
        X_a_train=X_a_train,

        X_t_test=X_t_test,
        X_a_test=X_a_test,

        y_test=y_test,

        y_min=np.asarray(
            w.scaler_t.data_min_[key_idx]
        ),

        y_max=np.asarray(
            w.scaler_t.data_max_[key_idx]
        ),

        target_names=np.asarray(
            train_t.columns.astype(str)
        ),

        aux_names=np.asarray(
            train_a.columns.astype(str)
        ),

        t_d_model=np.asarray(
            train_t.shape[1]
        ),
    )

    print("Đã lưu checkpoint và dữ liệu XAI cho MED-Gate.")

def add_calendar(df):
    """Thêm đặc trưng chu kỳ giờ/thứ; cột mục tiêu vẫn là cột đầu tiên."""
    df = df.copy()
    hour, dow = df.index.hour, df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


def add_lags(train_t, test_t, key, lags=(4, 28)):
    """Thêm cột tải điện trễ (4 bước = 24 giờ, 28 bước = 7 ngày) vào chuỗi mục tiêu.

    Lag được tính trên chuỗi nối train+test rồi tách lại: hàng test đầu tiên dùng
    giá trị cuối của train (quá khứ, hợp lệ). Mọi lag chỉ dùng giá trị ĐÃ QUAN SÁT.
    Các hàng đầu của train chưa đủ lịch sử được điền bằng giá trị sớm nhất.
    """
    import pandas as pd
    full = pd.concat([train_t, test_t])
    cols = []
    for lag in lags:
        name = f"{key}_lag{lag}"
        full[name] = full[key].shift(lag)
        cols.append(name)
    full[cols] = full[cols].bfill()
    return full.iloc[:len(train_t)], full.iloc[len(train_t):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="med",
                    choices=["med", "alpha01", "nomfa", "alpha0", "cal", "lag", "callag"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epoch", type=int, default=None, help="ghi đè số epoch tối đa (chạy thử)")
    ap.add_argument("--out", default="results/multiseed_v2")
    a = ap.parse_args()

    args = load_args()
    args.seed = a.seed
    if a.epoch:
        args.epoch = a.epoch
    if a.variant == "alpha01":
        args.loss_alpha = 0.1
    elif a.variant == "alpha0":
        args.loss_alpha = 0.0
    elif a.variant == "nomfa":
        args.transform_type = "concat"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, test_data = DataProcessor(args).preprocess()
    if a.variant in ("cal", "lag", "callag"):
        (train_a, train_t), (test_a, test_t) = train_data, test_data
        if a.variant in ("lag", "callag"):
            train_t, test_t = add_lags(train_t, test_t, args.key_var)
        if a.variant in ("cal", "callag"):
            train_t, test_t = add_calendar(train_t), add_calendar(test_t)
        train_data, test_data = (train_a, train_t), (test_a, test_t)
        args.t_d_model = train_t.shape[1]

    train_t, test_t = train_data[1], test_data[1]
    actual = test_t[args.key_var].to_numpy(dtype=float)

    # Giai đoạn 1: chọn epoch trên validation theo thời gian
    set_seed(a.seed)
    w_val = MEDModel(args)
    w_val.device = device
    t_val, best_epoch = fit_med_same_validation(w_val, train_data, args, device)

    # Giai đoạn 2: mô hình mới, huấn luyện lại trên toàn bộ train
    set_seed(a.seed)
    w = MEDModel(args)
    w.device = device
    n_params = count_parameters(w.model)
    t_fit = fit_med_full_train(w, train_data, args, device, epochs=best_epoch)

    # Giai đoạn 3: đánh giá trên test
    preds = np.asarray(w.test(test_data, train_data), dtype=float).reshape(-1)
    assert len(preds) == len(actual), (len(preds), len(actual))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    save_gate_xai_artifacts(
        w,
        train_data,
        test_data,
        out
    )

    m = regression_metrics(actual, preds)
    scale = float(train_t[args.key_var].max() - train_t[args.key_var].min())
    res = dict(
        variant=a.variant, seed=a.seed, best_epoch=best_epoch, max_epoch=int(args.epoch),
        mae=m["MAE"], mse=m["MSE"], rmse=m["RMSE"], mape=m["MAPE"], smape=m["sMAPE"],
        mae_norm=m["MAE"] / scale, mse_norm=m["MSE"] / scale ** 2,
        train_time=t_val + t_fit, n_params=n_params,
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.variant}_s{a.seed}.npy", preds)
    with open(out / f"{a.variant}_s{a.seed}.json", "w") as f:
        json.dump(res, f)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
