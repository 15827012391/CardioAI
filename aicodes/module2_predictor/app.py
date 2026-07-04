"""
CardioAI - 心血管疾病智能辅助系统
模块二：Flask 预测 API

功能：
  - /predict_cardio POST 接口，接收 11 个原始特征值
  - 内部执行特征工程（年龄转换、BMI 计算）后调用模型 Pipeline
  - 返回疾病概率 (probability) 和预测结果 (prediction: 0/1)

运行方式：
  python module2_predictor/app.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib
from dotenv import load_dotenv

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent  # module2_predictor/
PROJECT_ROOT = SCRIPT_DIR.parent  # aicodes/

load_dotenv(PROJECT_ROOT / ".env")

MODEL_PATH = SCRIPT_DIR / "cardio_predictor_model.pkl"

app = Flask(__name__)

# ──────────────────────────────────────────────
# 全局：延迟加载模型（首次请求时加载）
# ──────────────────────────────────────────────

_model_pipeline = None


def get_model():
    """加载（或返回缓存的）模型 Pipeline。"""
    global _model_pipeline
    if _model_pipeline is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"模型文件不存在：{MODEL_PATH}。请先运行 train_and_save.py 训练模型。"
            )
        _model_pipeline = joblib.load(MODEL_PATH)
    return _model_pipeline


# ──────────────────────────────────────────────
# 特征工程（与训练脚本保持一致）
# ──────────────────────────────────────────────

def engineer_features(data: dict) -> pd.DataFrame:
    """
    将 API 传入的 11 个原始特征转换为模型所需的 DataFrame。
    原始特征（11 个）：
      age(岁), gender, height, weight, ap_hi, ap_lo,
      cholesterol, gluc, smoke, alco, active
    """
    # 构造单行 DataFrame
    df = pd.DataFrame([data])

    # 年龄（输入已为岁数，直接取整）
    df["age_years"] = df["age"].round(0).astype(int)

    # BMI
    df["bmi"] = (df["weight"] / ((df["height"] / 100) ** 2)).round(1)

    # 保留模型所需的特征列（与训练时顺序一致）
    feature_cols = [
        "age_years", "height", "weight", "bmi", "ap_hi", "ap_lo",
        "gender", "cholesterol", "gluc", "smoke", "alco", "active",
    ]
    return df[feature_cols]


# ──────────────────────────────────────────────
# 路由
# ──────────────────────────────────────────────

@app.route("/")
def index():
    """渲染前端页面。"""
    return render_template("index.html")


@app.route("/predict_cardio", methods=["POST"])
def predict_cardio():
    """
    预测接口。

    请求体 JSON（11 个字段）：
    {
        "age": 50,          // 年龄（岁）
        "gender": 2,        // 1=女性, 2=男性
        "height": 168,      // 身高（cm）
        "weight": 62,       // 体重（kg）
        "ap_hi": 110,       // 收缩压（mmHg）
        "ap_lo": 80,        // 舒张压（mmHg）
        "cholesterol": 1,   // 胆固醇：1=正常, 2=偏高, 3=极高
        "gluc": 1,          // 血糖：1=正常, 2=偏高, 3=极高
        "smoke": 0,         // 是否吸烟：0=否, 1=是
        "alco": 0,          // 是否饮酒：0=否, 1=是
        "active": 1         // 是否运动：0=否, 1=是
    }

    返回 JSON：
    {
        "success": true,
        "prediction": 0,          // 0=无风险, 1=高风险
        "probability": 0.234,     // 心血管疾病概率（0~1）
        "risk_level": "低风险"
    }
    """
    # ── 校验请求 ──
    if not request.is_json:
        return jsonify({"success": False, "error": "请求体必须是 JSON 格式"}), 400

    data = request.get_json()

    # ── 校验必填字段 ──
    required_fields = [
        "age", "gender", "height", "weight",
        "ap_hi", "ap_lo", "cholesterol", "gluc",
        "smoke", "alco", "active",
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({
            "success": False,
            "error": f"缺少必填字段：{', '.join(missing)}",
        }), 400

    # ── 字段类型与取值范围基本校验 ──
    try:
        for field in required_fields:
            data[field] = float(data[field])
    except (ValueError, TypeError):
        return jsonify({"success": False, "error": "所有字段必须为数值类型"}), 400

    # ── 特征工程 ──
    try:
        X = engineer_features(data)
    except Exception as e:
        return jsonify({"success": False, "error": f"特征工程失败：{str(e)}"}), 400

    # ── 预测 ──
    try:
        pipeline = get_model()
        probability = float(pipeline.predict_proba(X)[0, 1])
        prediction = int(pipeline.predict(X)[0])
    except Exception as e:
        return jsonify({"success": False, "error": f"模型预测失败：{str(e)}"}), 500

    # ── 风险等级 ──
    if prediction == 0:
        risk_level = "低风险"
    else:
        if probability >= 0.7:
            risk_level = "高风险"
        else:
            risk_level = "中风险"

    return jsonify({
        "success": True,
        "prediction": prediction,
        "probability": round(probability, 4),
        "risk_level": risk_level,
    })


# ──────────────────────────────────────────────
# 健康检查
# ──────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": _model_pipeline is not None})


# ──────────────────────────────────────────────
# 启动
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("[CardioAI] 预测 API 启动中...")
    print(f"   模型路径：{MODEL_PATH}")
    print(f"   启动地址：http://127.0.0.1:5000")
    print(f"   POST 接口：http://127.0.0.1:5000/predict_cardio")
    # 预加载模型（可选）
    try:
        get_model()
        print("   [OK] 模型已预加载")
    except FileNotFoundError as e:
        print(f"   [WARN] {e}")
    app.run(host="0.0.0.0", port=5000, debug=False)
