import asyncio
import json
import sys
import pandas as pd
import configs.config as config

from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    ModelSettings,
    OpenAIChatCompletionsModel,
    function_tool,
    set_tracing_disabled
)

from data_preprocess.train import (
    load_model, 
    detect_anomaly
)

set_tracing_disabled(True)

SKILLS = {
    "temperature": "設備溫度過高或過低",
    "pressure": "設備壓力過高或過低",
    "vibration": "設備震動過高",
    "unknown_anomaly": "模型判定異常，但無明確超標項目"
}

def check_reason(temp, pressure, vibration):
    reasons = {}

    if temp > 52:
        reasons["temperature"] = "溫度過高"
    elif temp < 43:
        reasons["temperature"] = "溫度過低"

    if pressure > 1.08:
        reasons["pressure"] = "壓力過高"
    elif pressure < 0.97:
        reasons["pressure"] = "壓力過低"

    if vibration > 0.07:
        reasons["vibration"] = "震動過高"

    return reasons

def inspect_row(model, row):

    temp = row["temp"]
    pressure = row["pressure"]
    vibration = row["vibration"]

    reasons = check_reason(temp, pressure, vibration)
    result = detect_anomaly(model, temp, pressure, vibration)

    is_abnormal = (bool(reasons) or result["status"] == "abnormal")

    # 建立整合資訊
    event = {
        "timestamp": row["timestamp"],
        "sensor_data": {
            "temp": temp,
            "pressure": pressure,
            "vibration": vibration
        },
        "rule_based": {
            "is_abnormal": bool(reasons),
            "reasons": reasons
        },
        "isolation_forest": {
            "status": result["status"],
            "anomaly_score": result["anomaly_score"]
        },
        "is_abnormal": is_abnormal
    }

    return event

def read_skill(name: str) -> str:

    if name not in SKILLS:
        raise ValueError(f"不支援的 Skill：{name}")
    
    path = config.SKILL_PATH / name / "SKILL.md"

    if not path.exists():
        raise FileNotFoundError(f"找不到 Skill：{path}")

    content = path.read_text(encoding="utf-8")

    return content

@function_tool
def load_skill(names: list[str]) -> str:
    """
    根據設備異常情境，載入對應的設備異常分析指引。

    可使用的 Skill:

    temperature: 溫度過高或過低。
    pressure: 壓力過高或過低。
    vibration: 震動過高。
    unknown: 模型異常但沒有規則超標。

    Args:
        names: 需要載入的 Skill 名稱清單，可以一次指定多個 Skill。
    """

    texts = []

    # 移除重複的 Skill
    names = list(dict.fromkeys(names))

    for name in names:
        content = read_skill(name)
        texts.append(content)

    return "\n\n".join(texts)

INSTRUCTIONS = f"""
你是一位智慧工廠設備異常監控助理。

你的任務是根據感測器資料、Rule-Based 檢測結果、
Isolation Forest 預測結果及設備維護指引，
分析設備異常並提供具體的查核建議。

【輸入資料說明】
timestamp: 設備資料紀錄時間。
sensor_data: 設備目前的溫度、壓力及震動數值。
rule_based: 根據設備異常門檻進行判斷的結果。
isolation_forest: 機器學習模型的異常判斷結果及異常分數。
is_abnormal: 整合 Rule-Based 與 Isolation Forest 的最終判斷結果。

【可使用的工具】
load_skill: 根據設備異常類型，取得對應的設備分析指引。

【可使用的 Skills】
{SKILLS}

【工作流程】
1. 閱讀設備感測器數值。
2. 閱讀 Rule-Based 與 Isolation Forest 的檢測結果。
3. 根據異常情境，自主選擇適合的 Skills。
4. 必須呼叫 load_skill 工具取得對應的設備分析指引。
5. 如果存在多項異常，請一次載入多個對應的 Skills。
6. 如果只有 Isolation Forest 判斷異常，且 Rule-Based 未偵測到任何明確異常，請使用 unknown_anomaly Skill。
7. 根據取得的 Skill 內容及設備檢測結果進行分析。
8. 取得必要資訊後直接回答，避免重複呼叫工具。

【回答限制】
- 使用繁體中文回答。
- 不得修改原始感測器數值。
- 不得修改原始異常檢測結果。
- 不得捏造未提供的設備資訊。
- 不得捏造歷史資料或設備運作趨勢。
- 不得將異常分數解釋為故障機率。
- 不得直接斷定設備故障原因。
- 不得提供未經核准的設備操作指令。
- 不需要描述工具調用過程。
- 僅輸出最終分析結果。

【輸出格式】
【異常分析】
簡短說明設備異常情況。
【可能原因】
根據設備指引說明可能原因，資料不足時請明確說明。
【建議查核項目】
1. 第一項查核建議
2. 第二項查核建議
"""

def build_agent(client):
    agent = Agent(
        name="Smart Factory Alert Agent",
        instructions=INSTRUCTIONS,
        model=OpenAIChatCompletionsModel(
            model=config.MODEL,
            openai_client=client
        ),
        model_settings=ModelSettings(
            temperature=0.1,
            extra_body={
                "reasoning_effort": "low"
            }
        ),
        tools=[load_skill]
    )

    return agent

async def analyze(agent, event):

    user_input = json.dumps(event, ensure_ascii=False)

    # 執行 Agent
    result = await asyncio.wait_for(
        Runner.run(
            starting_agent=agent,
            input=user_input,
            max_turns=3
        ),
        timeout=120
    )

    # 取得 Agent 最終回答
    answer = (result.final_output or "").strip()

    return answer

async def monitor(agent, model, row):

    event = inspect_row(model, row)

    sensor_data = event["sensor_data"]
    rule_result = event["rule_based"]
    model_result = event["isolation_forest"]
    is_abnormal = event["is_abnormal"]

    status = "ALERT" if is_abnormal else "NORMAL"

    print(
        f"[{event['timestamp']}] "
        f"{status} | "
        f"IF={model_result['status']} | "
        f"Score={model_result['anomaly_score']:.4f}",
        flush=True
    )

    # 沒有異常不啟動 agent
    if not is_abnormal:
        return

    print("=" * 55)
    print(f"Temperature : {sensor_data['temp']} °C")
    print(f"Pressure    : {sensor_data['pressure']}")
    print(f"Vibration   : {sensor_data['vibration']}")
    print("Rule-Based:", list(rule_result["reasons"].values()) or "無明確超標")
    print("Isolation Forest:", model_result["status"])
    print("Anomaly Score:", model_result["anomaly_score"])
    print("基本建議：核對感測器讀值，記錄事件時間及超標項目。", flush=True)

    try:
        answer = await analyze(agent=agent, event=event)
        print("\nAI Analysis")
        print(answer)
    except Exception as e:
        print(f"\n[Agent Error] ", f"{type(e).__name__}: {e}")

    print("=" * 55)

def load_sensor_data(use_csv):
    # csv 資料
    if use_csv:
        columns = ["timestamp", "temp", "pressure", "vibration"]
        df = pd.read_csv(config.CSV_PATH, usecols=columns)
        df = df.sort_values(by="timestamp").reset_index(drop=True)
        rows = df.iloc[config.TRAIN_SIZE:].to_dict(orient="records")
    # 手動資料
    else:
        rows = [
            {
                "timestamp": "08:00",
                "temp": 47.5,
                "pressure": 1.02,
                "vibration": 0.03
            },
            {
                "timestamp": "08:04",
                "temp": 57.2,
                "pressure": 1.13,
                "vibration": 0.09
            }
        ]

    return rows

async def main():
    # 載入模型
    model = load_model()
    print("Model Loaded...")

    use_csv = "--csv" in sys.argv

    rows = load_sensor_data(use_csv)
    print(f"Data Loaded: {len(rows)} records")

    async with AsyncOpenAI(base_url=config.BASE_URL, api_key="ollama", timeout=120, max_retries=0) as client:
        agent = build_agent(client)

        print("Start Monitoring...")
        for row in rows:
            await monitor(agent=agent, model=model, row=row)
            await asyncio.sleep(1)

        print("Monitoring Completed")

if __name__ == "__main__":
    asyncio.run(main())