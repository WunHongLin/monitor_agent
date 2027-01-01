import configs.config as config
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from data_preprocess.preprocessing import preprocessing

# 建立模型
def build_model():

    model = IsolationForest(
        n_estimators=100,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    return model

# 訓練模型
def train_model(model, X_train):

    model.fit(X_train)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    print(f"模型已儲存至：{config.MODEL_PATH}")

    return model

# 下載模型
def load_model():

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("尚未建立模型，請先執行模型訓練")

    model = joblib.load(config.MODEL_PATH)

    return model

# 預測分數
def predict_model(model, X_test):

    predictions = model.predict(X_test)
    # 轉成 binary 
    predictions = np.where(predictions == -1, 1, 0)
    # 取得分數
    anomaly_scores = -model.score_samples(X_test)

    return predictions, anomaly_scores

# 模型評估
def evaluate_model(y_test, predictions):

    y_true = y_test.map({
        "normal": 0,
        "abnormal": 1
    })

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    # 混淆矩陣
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("=" * 45)
    print("Model Evaluation")
    print("=" * 45)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    print(f"\nTrue Negative  (TN): {tn}")
    print(f"False Positive (FP): {fp}")
    print(f"False Negative (FN): {fn}")
    print(f"True Positive  (TP): {tp}")

    print("\nClassification Report")

    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Abnormal"],
            digits=4,
            zero_division=0
        )
    )

# 整理最終結果
def get_results(X_test, y_test, predictions, anomaly_scores):

    results = X_test.copy()

    # 真實標籤
    results["actual_label"] = y_test
    # 預測標籤
    results["predicted_label"] = np.where(predictions == 1, "abnormal", "normal")
    # 異常分數
    results["anomaly_score"] = anomaly_scores.round(4)
    # 判斷預測是否正確
    results["correct"] = (
        results["actual_label"] == results["predicted_label"]
    )

    return results

def detect_anomaly(model, temp, pressure, vibration):

    # 建立單筆感測器資料
    sensor_data = pd.DataFrame([{
        "temp": temp,
        "pressure": pressure,
        "vibration": vibration
    }])

    # 模型預測
    prediction = model.predict(sensor_data)[0]

    # 取得異常分數
    anomaly_score = -model.score_samples(sensor_data)[0]

    # 回傳結構化結果
    result = {
        "temp": temp,
        "pressure": pressure,
        "vibration": vibration,
        "status": "abnormal" if prediction == -1 else "normal",
        "anomaly_score": round(float(anomaly_score), 4)
    }

    return result


if __name__ == "__main__":

    X_train, X_test, y_test = preprocessing()

    print("Data Loading Completed")

    # 建立&訓練模型
    model = build_model()
    model = train_model(model, X_train)

    print("\nModel Training Completed")
    print("Anomaly Threshold:", -model.offset_)

    # 評估測試集
    predictions, anomaly_scores = predict_model(model, X_test)
    evaluate_model(y_test, predictions)

    # 整理預測結果
    results = get_results(X_test, y_test, predictions, anomaly_scores)
    print("\n前 10 筆預測結果")
    print(results.head(10).to_string())

    # 顯示異常資料
    abnormal_data = results[results["predicted_label"] == "abnormal"]

    print("\n異常資料")
    print(abnormal_data.to_string())
    print(f"\n偵測到的異常筆數：{len(abnormal_data)}")

    # 顯示錯誤資料
    error_data = results[results["correct"] == False]

    print("\n預測錯誤的資料")
    print(error_data.to_string())
    print(f"\n預測錯誤筆數：{len(error_data)}")
