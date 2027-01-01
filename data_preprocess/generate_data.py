from pathlib import Path

import configs.config as config
import numpy as np
import pandas as pd

def generate_data(seed=config.SEED):

    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "timestamp": pd.date_range(
            start="2026-12-01 08:00:00",
            periods=config.N_ROWS,
            freq="min"
        ),
        "temp": rng.uniform(45, 50, config.N_ROWS).round(2),
        "pressure": rng.uniform(1.00, 1.05, config.N_ROWS).round(3),
        "vibration": rng.uniform(0.02, 0.04, config.N_ROWS).round(3),
        "label": "normal"
    })

    cases = [
        ("temp", 53, 58),           # 溫度過高
        ("temp", 38, 42),           # 溫度過低
        ("pressure", 1.09, 1.15),   # 壓力過高
        ("pressure", 0.90, 0.96),   # 壓力過低
        ("vibration", 0.08, 0.12)   # 震動過高
    ]

    # 假設每一種異常都是10筆資料
    per_case = 10

    rows = rng.choice(
        np.arange(config.N_ROWS),
        size=len(cases) * per_case,
        replace=False
    )

    for i, (column, low, high) in enumerate(cases):
        idx = rows[i * per_case : (i + 1) * per_case]

        # 修改數值並標記為異常
        df.loc[idx, column] = rng.uniform(low, high, per_case).round(3)
        df.loc[idx, "label"] = "abnormal"

    return df

if __name__ == "__main__":
    config.CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 生成資料
    data = generate_data()
    data.to_csv(config.CSV_PATH, index=False)

    # 顯示資料生成結果
    print(f"\n已寫入 {len(data)} 筆資料至 {config.CSV_PATH}")

    print("\n資料標籤分布")
    print(data["label"].value_counts().to_string())