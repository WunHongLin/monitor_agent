from pathlib import Path

# generate data
CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sensor_data.csv"
N_ROWS = 500       # 資料總筆數
TRAIN_SIZE = 300   # 訓練資料筆數
SEED = 42          # 隨機種子

# train model
MODEL_PATH = (Path(__file__).resolve().parent.parent / "model"/ "model.joblib")

# agent
SKILL_PATH = Path(__file__).resolve().parent.parent / "skills"
MODEL = "qwen3:4b"
BASE_URL = "http://127.0.0.1:11434/v1"