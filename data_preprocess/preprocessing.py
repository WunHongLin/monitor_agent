import configs.config as config
import numpy as np
import pandas as pd

FEATURES = ["temp", "pressure", "vibration"]

def preprocessing(file_path=config.CSV_PATH):
    # 讀 CSV
    df = pd.read_csv(file_path)

    required = ["timestamp", *FEATURES, "label"]
    # 檢查缺失值
    missing = [col for col in required if col not in df.columns]
    if missing: 
        raise ValueError(f"缺少欄位 {missing}")

    # 整理資料 (排序&型態轉換)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df = df.sort_values(by="timestamp").reset_index(drop=True)

    # 切分訓練&測試集，用來做下一步模型訓練
    train = df.iloc[:config.TRAIN_SIZE]
    test = df.iloc[config.TRAIN_SIZE:]

    X_train = train[FEATURES].copy()
    X_test = test[FEATURES].copy()

    # 保留測試集標籤供後續模型評估
    y_test = test["label"].copy()

    return X_train, X_test, y_test


if __name__ == "__main__":

    X_train, X_test, y_test = preprocessing()

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    print("\n測試集標籤分布")
    print(y_test.value_counts().to_string())