# ❤️ CardioAI - 心血管疾病智能辅助系统

> **三个模块，三位一体：可视化探索 → 智能预测 → 语音问答**

CardioAI 是一个面向心血管疾病防治场景的 AI 辅助系统，包含三大功能模块，覆盖从**数据分析**、**风险预测**到**智能问答**的全流程。

---

## 📦 项目结构

```
ai_coding/
├── README.md                                  ← 本文件
├── .env                                       ← API Key 及数据路径配置
├── requirements.txt                           ← Python 依赖清单
│
├── data/
│   └── 心血管疾病.xlsx                          ← 原始数据集
│
├── module1_dashboard/
│   └── cardio_dashboard.py                     ← 模块一：数据可视化仪表盘
│
├── module2_predictor/
│   ├── app.py                                 ← 模块二：Flask 预测 API
│   ├── train_and_save.py                      ← XGBoost 模型训练脚本
│   ├── cardio_predictor_model.pkl             ← 训练好的模型 Pipeline
│   └── templates/
│       └── index.html                         ← 预测页面前端
│
└── module3_voice_assistant/
    ├── voice_assistant_app.py                  ← 模块三：语音问答 API
    └── templates/
        └── voice_index.html                   ← 语音问答前端
```

---

## 🧩 模块详解

### 模块一：数据仪表盘（Streamlit）

使用 **Streamlit + Plotly** 构建的交互式数据看板。

| 功能 | 说明 |
|------|------|
| 数据加载与清洗 | 自动处理异常值（血压逻辑校验、极端值过滤） |
| 特征工程 | 年龄天→年转换、BMI 计算、类别映射 |
| 交互筛选 | 按年龄范围、性别、病史进行筛选 |
| KPI 指标 | 记录总数、患者数、风险率 |
| 交互图表 | 年龄分布直方图、BMI 类别堆叠柱状图 |

**启动方式：**
```bash
cd aicodes
streamlit run module1_dashboard/cardio_dashboard.py
```

---

### 模块二：风险预测（Flask + XGBoost）

基于 11 个原始特征的心血管疾病风险预测服务。

**特征输入（11 项）：**
- 👤 年龄、性别
- 📏 身高、体重
- ❤️ 收缩压、舒张压
- 🩸 胆固醇、血糖等级
- 🚬 吸烟、饮酒、运动习惯

**技术栈：**
- **模型**：XGBoost 分类器（`train_and_save.py` 训练 Pipeline，含 `StandardScaler` + `OneHotEncoder`）
- **后端**：Flask
- **输出**：患病概率 (0~1) + 风险等级（低/中/高）

**启动方式：**
```bash
cd aicodes
# 先训练模型（首次运行）
python module2_predictor/train_and_save.py
# 再启动服务
python module2_predictor/app.py
# 访问 http://127.0.0.1:5000
```

---

### 模块三：AI 语音问答（Flask + DeepSeek + CosyVoice）

支持**语音播报**的心血管健康智能问答助手。

| 组件 | 作用 |
|------|------|
| 🔗 DeepSeek API | 理解心血管健康问题并生成专业回答 |
| 🔊 CosyVoice TTS | 将文字回答合成为自然语音（MP3） |
| 🌐 Flask + HTML | 前端实时展示文字 + 自动播放语音 |

**启动方式：**
```bash
cd aicodes
python module3_voice_assistant/voice_assistant_app.py
# 访问 http://127.0.0.1:5001
```

**配置要求（`.env` 文件）：**
```env
DEEPSEEK_API_KEY=sk-xxx           # DeepSeek API Key
DASHSCOPE_API_KEY=sk-xxx          # 阿里云 DashScope API Key（用于 CosyVoice TTS）
DATA_PATH=...\data\心血管疾病.xlsx  # 数据文件路径
```

---

## ⚙️ 安装与配置

### 环境要求
- Python ≥ 3.10
- 依赖：见 `requirements.txt`

### 安装步骤

```bash
# 1. 创建虚拟环境（推荐）
conda create -n cardioenv python=3.10
conda activate cardioenv

# 2. 安装依赖
cd aicodes
pip install -r requirements.txt

# 3. 配置环境变量
#    编辑 .env 文件，填入你的 API Key 和数据路径

# 4. （可选）训练预测模型
python module2_predictor/train_and_save.py

# 5. 启动任意模块（见上方各模块说明）
```

---

## 🚀 快速体验

```bash
# 终端 1 - 数据看板
streamlit run module1_dashboard/cardio_dashboard.py

# 终端 2 - 风险预测 (端口 5000)
python module2_predictor/app.py

# 终端 3 - 语音问答 (端口 5001)
python module3_voice_assistant/voice_assistant_app.py
```

三个服务可独立运行，互不依赖，端口区分如下：

| 服务 | 端口 | 访问地址 |
|------|------|----------|
| 数据仪表盘 | Streamlit 默认 (8501) | `http://localhost:8501` |
| 风险预测 | 5000 | `http://localhost:5000` |
| 语音问答 | 5001 | `http://localhost:5001` |

---

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| 数据处理 | Pandas, NumPy, openpyxl |
| 机器学习 | scikit-learn, XGBoost, joblib |
| 可视化 | Streamlit, Plotly |
| 后端 API | Flask |
| LLM | DeepSeek（通过 LangChain OpenAI 兼容接口） |
| 语音合成 | 阿里云 CosyVoice（DashScope） |
| 环境配置 | python-dotenv |

---

## ⚠️ 免责声明

本系统仅供**学习和参考**用途，**不构成医疗建议**。所有预测结果和回答内容仅供参考，不能替代专业医生的诊断和治疗建议。如有身体不适，请及时就医。

---

## 📄 许可证

MIT License © 2026
