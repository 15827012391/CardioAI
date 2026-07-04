"""
CardioAI - 心血管疾病智能辅助系统
模块二：模型训练与保存（一次性脚本）

功能：
  - 加载数据，执行与模块一相同的清洗与特征工程
  - 构建包含 StandardScaler + OneHotEncoder 的预处理器
  - 训练 XGBClassifier，保存完整 Pipeline 至 .pkl 文件

运行方式：
  python module2_predictor/train_and_save.py

输出：
  module2_predictor/cardio_predictor_model.pkl
"""

import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib
from dotenv import load_dotenv

# ============================================================
# 1. 配置
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent  # module2_predictor/
PROJECT_ROOT = SCRIPT_DIR.parent  # aicodes/

load_dotenv(PROJECT_ROOT / ".env")
DATA_PATH = os.getenv("DATA_PATH") or str(
    PROJECT_ROOT.parent / "data" / "心血管疾病.xlsx"
)
MODEL_SAVE_PATH = SCRIPT_DIR / "cardio_predictor_model.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ============================================================
# 2. 数据加载与清洗（与 dashboard 保持一致）
# ============================================================

def load_and_clean_data(file_path: str) -> pd.DataFrame:
    """加载数据、特征工程、异常值清洗。返回清洗后的 DataFrame（不含 id）。"""
    df = pd.read_excel(file_path)

    # --- 特征工程 ---
    df["age_years"] = (df["age"] / 365.25).round(0).astype(int)
    df["bmi"] = (df["weight"] / ((df["height"] / 100) ** 2)).round(1)

    # --- 异常值清洗 ---
    df = df[df["ap_lo"] < df["ap_hi"]]                        # 舒张压 < 收缩压
    df = df[df["ap_hi"].between(90, 250)]                     # 收缩压 [90, 250]
    df = df[df["ap_lo"].between(60, 150)]                     # 舒张压 [60, 150]

    # --- 删除无关列 ---
    # id 无预测意义，age(原始天数)替换为 age_years
    df.drop(columns=["id", "age"], inplace=True)

    return df.reset_index(drop=True)


# ============================================================
# 3. 特征与目标拆分
# ============================================================

def prepare_features_targets(df: pd.DataFrame):
    """
    将 DataFrame 拆分为特征矩阵 X 和目标向量 y。
    连续特征做 StandardScaler，分类特征做 OneHotEncoder。
    """
    # 目标列
    y = df["cardio"].values

    # 特征列
    feature_df = df.drop(columns=["cardio"])

    # 定义列组
    numeric_features = ["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo"]
    categorical_features = ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]

    # 确保列存在（清洗后可能有缺失）
    numeric_features = [c for c in numeric_features if c in feature_df.columns]
    categorical_features = [c for c in categorical_features if c in feature_df.columns]

    X = feature_df[numeric_features + categorical_features]

    return X, y, numeric_features, categorical_features


# ============================================================
# 4. 构建 Pipeline 并训练
# ============================================================

def build_pipeline(numeric_features, categorical_features) -> Pipeline:
    """返回包含预处理器 + XGBClassifier 的完整 Pipeline。"""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    use_label_encoder=False,
                    random_state=RANDOM_STATE,
                    verbosity=0,
                ),
            ),
        ]
    )

    return pipeline


# ============================================================
# 5. 主流程
# ============================================================

def main() -> None:
    print("=" * 60)
    print("CardioAI - 模型训练")
    print("=" * 60)

    # 5.1 加载清洗
    print(f"\n[1/4] 加载数据：{DATA_PATH}")
    df = load_and_clean_data(DATA_PATH)
    print(f"     清洗后样本数：{len(df):,}")
    print(f"     正例（cardio=1）占比：{df['cardio'].mean():.1%}")

    # 5.2 拆分特征
    print("\n[2/4] 特征工程与拆分")
    X, y, numeric_cols, categorical_cols = prepare_features_targets(df)
    print(f"     连续特征：{numeric_cols}")
    print(f"     分类特征：{categorical_cols}")
    print(f"     特征矩阵形状：{X.shape}")

    # 5.3 构建并训练 Pipeline
    print("\n[3/4] 训练 XGBoost 模型 ...")
    pipeline = build_pipeline(numeric_cols, categorical_cols)
    pipeline.fit(X, y)
    print(f"     训练完成")

    # 5.4 保存模型
    print(f"\n[4/4] 保存 Pipeline 至：{MODEL_SAVE_PATH}")
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"     文件大小：{MODEL_SAVE_PATH.stat().st_size / 1024:.1f} KB")

    # 5.5 简单自检
    print("\n" + "-" * 60)
    print("自检：加载模型并预测训练集前 5 条")
    loaded = joblib.load(MODEL_SAVE_PATH)
    preds = loaded.predict(X.head(5))
    probs = loaded.predict_proba(X.head(5))[:, 1]
    for i, (p, prob) in enumerate(zip(preds, probs)):
        print(f"   样本 {i+1} → 预测={p}, 概率={prob:.4f}")
    print("-" * 60)
    print("[OK] 模型训练与保存完成！")


if __name__ == "__main__":
    main()
