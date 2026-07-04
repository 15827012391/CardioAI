"""
CardioAI - 心血管疾病智能辅助系统
模块一：数据可视化仪表盘 (Streamlit)

功能：
  - 数据加载与清洗（@st.cache_data 缓存优化）
  - 特征工程（年龄天→年、BMI 计算、类别映射）
  - 异常值处理（血压逻辑校验与极端值过滤）
  - 交互式侧边栏筛选器（年龄、性别、病史）
  - Plotly Express 交互式图表（年龄分布直方图、BMI 堆叠柱状图）

运行方式：
  streamlit run module1_dashboard/cardio_dashboard.py
"""

import os
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

# ============================================================
# 1. 配置与路径
# ============================================================

# 脚本位置：.../aicodes/module1_dashboard/cardio_dashboard.py
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # aicodes/

# 加载 .env 环境变量（从项目根目录加载）
load_dotenv(PROJECT_ROOT / ".env")

# 数据路径：优先从 .env 读取，否则使用约定路径
DATA_PATH = os.getenv("DATA_PATH")
if not DATA_PATH:
    DATA_PATH = str(PROJECT_ROOT.parent / "data" / "心血管疾病.xlsx")

st.set_page_config(
    page_title="CardioAI - 心血管疾病数据看板",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. 数据加载与清洗（缓存优化）
# ============================================================

@st.cache_data(show_spinner="🔄 正在加载与清洗数据，请稍候...")
def load_and_clean_data(file_path: str) -> pd.DataFrame:
    """
    加载 Excel 数据，执行清洗与特征工程。

    Parameters
    ----------
    file_path : str
        Excel 文件绝对路径。

    Returns
    -------
    pd.DataFrame
        清洗后的数据框，包含新增特征列。
    """
    # ---------- 加载 ----------
    df = pd.read_excel(file_path)

    # ---------- 特征工程 ----------
    # 年龄：天 → 年（四舍五入取整）
    df["age_years"] = (df["age"] / 365.25).round(0).astype(int)

    # BMI = weight(kg) / (height(m))^2
    df["bmi"] = (df["weight"] / ((df["height"] / 100) ** 2)).round(1)

    # ---------- 异常值处理 ----------
    record_before = len(df)

    # 1) 舒张压 >= 收缩压 → 删除
    df = df[df["ap_lo"] < df["ap_hi"]]

    # 2) 收缩压 ∉ [90, 250] → 删除
    df = df[df["ap_hi"].between(90, 250)]

    # 3) 舒张压 ∉ [60, 150] → 删除
    df = df[df["ap_lo"].between(60, 150)]

    cleaned_count = record_before - len(df)

    # ---------- 类别映射 ----------
    # 胆固醇：1=正常, 2=偏高, 3=极高
    chol_map = {1: "正常", 2: "偏高", 3: "极高"}
    df["cholesterol_label"] = df["cholesterol"].map(chol_map)

    # 血糖：1=正常, 2=偏高, 3=极高
    gluc_map = {1: "正常", 2: "偏高", 3: "极高"}
    df["gluc_label"] = df["gluc"].map(gluc_map)

    # 性别映射（兼容 1/2 和 0/1 两种编码）
    gender_vals = sorted(df["gender"].unique())
    if gender_vals == [1, 2]:
        gender_map = {1: "女性", 2: "男性"}
    elif gender_vals == [0, 1]:
        gender_map = {0: "女性", 1: "男性"}
    else:
        gender_map = {v: f"未知({v})" for v in gender_vals}
    df["gender_label"] = df["gender"].map(gender_map)

    # BMI 分类
    def _bmi_category(bmi_val: float) -> str:
        if bmi_val < 18.5:
            return "偏瘦"
        elif bmi_val < 24:
            return "正常"
        elif bmi_val < 28:
            return "超重"
        else:
            return "肥胖"

    df["bmi_category"] = df["bmi"].apply(_bmi_category)

    # 记录清洗信息至 st.session_state 供 UI 展示
    st.session_state["cleaned_count"] = cleaned_count

    return df


# ============================================================
# 3. 主界面
# ============================================================

def main() -> None:
    """Streamlit 应用主逻辑。"""

    # ---------- 标题 ----------
    st.title("❤️️ CardioAI - 心血管疾病数据看板")
    st.markdown("---")

    # ---------- 加载数据 ----------
    try:
        df = load_and_clean_data(DATA_PATH)
    except FileNotFoundError:
        st.error(f"❌ 数据文件未找到：{DATA_PATH}")
        st.info("请检查 `.env` 中 `DATA_PATH` 配置或数据文件是否存在。")
        st.stop()
    except Exception as e:
        st.error(f"❌ 数据加载失败：{e}")
        st.stop()

    cleaned_count = st.session_state.get("cleaned_count", 0)
    if cleaned_count > 0:
        st.success(f"✅ 数据加载完成，已清理 {cleaned_count} 条异常记录。")

    # ---------- 侧边栏筛选器 ----------
    st.sidebar.header("🔍 数据筛选器")

    # 年龄范围滑块
    age_min, age_max = int(df["age_years"].min()), int(df["age_years"].max())
    age_range = st.sidebar.slider(
        "🎂 年龄范围（岁）",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
    )

    # 性别多选
    gender_opts = sorted(df["gender_label"].unique())
    selected_genders = st.sidebar.multiselect(
        "👤 性别", options=gender_opts, default=gender_opts
    )

    # 心血管疾病多选
    cardio_opts = sorted(df["cardio"].unique())
    cardio_display = {0: "无病史", 1: "有病史"}
    selected_cardio = st.sidebar.multiselect(
        "❤️ 心血管疾病",
        options=cardio_opts,
        default=cardio_opts,
        format_func=lambda x: cardio_display.get(x, str(x)),
    )

    # ---------- 应用筛选 ----------
    mask = (
        df["age_years"].between(age_range[0], age_range[1])
        & df["gender_label"].isin(selected_genders)
        & df["cardio"].isin(selected_cardio)
    )
    filtered_df = df.loc[mask].copy()
    total = len(filtered_df)

    # ---------- KPI 指标行 ----------
    if total > 0:
        patient_count = int(filtered_df["cardio"].sum())
        risk_rate = patient_count / total * 100
    else:
        patient_count = 0
        risk_rate = 0.0

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="📊 筛选后记录数", value=f"{total:,}")
    with col2:
        st.metric(label="❤️ 心血管疾病患者数", value=f"{patient_count:,}")
    with col3:
        st.metric(
            label="📈 心血管疾病风险率",
            value=f"{risk_rate:.1f}%",
            delta=f"{'⚠️ 偏高' if risk_rate > 50 else '✅ 正常'}",
        )

    st.markdown("---")

    # ---------- 空数据守卫 ----------
    if total == 0:
        st.warning("当前筛选条件下无数据，请调整筛选器。")
        st.stop()

    # ---------- 图表 1：年龄分布直方图（按 cardio 分色） ----------
    st.subheader("📊 年龄分布（按心血管疾病状态）")

    fig1 = px.histogram(
        filtered_df,
        x="age_years",
        color="cardio",
        barmode="overlay",
        histnorm="percent",
        nbins=30,
        opacity=0.65,
        labels={
            "age_years": "年龄（岁）",
            "cardio": "心血管疾病",
            "count": "占比（%）",
        },
        color_discrete_map={0: "#4CAF50", 1: "#F44336"},
    )
    fig1.update_layout(
        legend=dict(
            title="心血管疾病",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        bargap=0.05,
    )
    fig1.for_each_trace(
        lambda t: t.update(
            name=cardio_display.get(int(t.name), t.name) if t.name else t.name
        )
    )
    st.plotly_chart(fig1, use_container_width=True)

    # ---------- 图表 2：BMI 类别 vs cardio 堆叠柱状图 ----------
    st.subheader("📊 BMI 类别与心血管疾病关系")

    bmi_order = ["偏瘦", "正常", "超重", "肥胖"]
    # 聚合计数
    bmi_agg = (
        filtered_df.groupby(["bmi_category", "cardio"], observed=True)
        .size()
        .reset_index(name="count")
    )
    bmi_agg["bmi_category"] = pd.Categorical(
        bmi_agg["bmi_category"], categories=bmi_order, ordered=True
    )
    bmi_agg.sort_values("bmi_category", inplace=True)

    fig2 = px.bar(
        bmi_agg,
        x="bmi_category",
        y="count",
        color="cardio",
        barmode="stack",
        labels={
            "bmi_category": "BMI 类别",
            "count": "人数",
            "cardio": "心血管疾病",
        },
        color_discrete_map={0: "#4CAF50", 1: "#F44336"},
        category_orders={"bmi_category": bmi_order},
    )
    fig2.update_layout(
        legend=dict(
            title="心血管疾病",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        bargap=0.15,
    )
    fig2.for_each_trace(
        lambda t: t.update(
            name=cardio_display.get(int(t.name), t.name) if t.name else t.name
        )
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ---------- 数据预览 ----------
    with st.expander("📋 数据预览（清洗后，最多 100 行）"):
        st.dataframe(filtered_df.head(100), use_container_width=True)
        st.caption(f"共 {total:,} 条记录符合当前筛选条件")


# ============================================================
# 4. 入口
# ============================================================

if __name__ == "__main__":
    main()
