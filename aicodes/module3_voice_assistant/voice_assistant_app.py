"""
CardioAI - 心血管疾病智能辅助系统
模块三：AI 语音问答助手 (Flask)

功能：
  - POST /ask 接口：接收用户心血管健康问题
  - 调用 DeepSeek (ChatOpenAI) 获取专业回答
  - 调用 CosyVoice (DashScope TTS) 将回答合成为语音
  - 返回 JSON：{"text_answer": "...", "audio_base64": "..."}
  - 前端页面以 <audio> 自动播放语音并展示文字

运行方式：
  python module3_voice_assistant/voice_assistant_app.py
"""

import os
import json
import base64
from pathlib import Path

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent  # module3_voice_assistant/
PROJECT_ROOT = SCRIPT_DIR.parent  # aicodes/

load_dotenv(PROJECT_ROOT / ".env")

app = Flask(__name__)

# ──────────────────────────────────────────────
# DeepSeek 客户端（通过 OpenAI 兼容接口）
# ──────────────────────────────────────────────

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# System prompt：专业心血管健康顾问
SYSTEM_PROMPT = (
    "你是一名专业心血管健康顾问。你的职责是：\n"
    "1. 用通俗易懂的语言回答用户关于心血管健康的问题\n"
    "2. 根据用户提供的体检指标（如血压、血糖、胆固醇等）给出健康建议\n"
    "3. 强调本回答仅供参考，不能替代专业医疗诊断\n"
    "4. 在必要时建议用户咨询医生\n"
    "请注意回答简洁、准确，每次回答控制在 200 字以内。"
)

# 全局缓存 ChatOpenAI 实例
_llm = None


def get_llm():
    """获取（或初始化）DeepSeek LLM 实例。"""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com/v1",
            temperature=0.7,
            max_tokens=1024,
        )
    return _llm


# ──────────────────────────────────────────────
# CosyVoice 语音合成（同步调用）
# ──────────────────────────────────────────────

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# 设置 dashscope 全局 API Key（新版 SDK 不接收构造函数参数）
if DASHSCOPE_API_KEY:
    dashscope.api_key = DASHSCOPE_API_KEY


def synthesize_speech(text: str) -> bytes:
    """
    使用 CosyVoice TTS 将文本合成为 MP3 音频字节。

    Parameters
    ----------
    text : str
        要合成语音的文本。

    Returns
    -------
    bytes
        MP3 音频二进制数据。
    """
    # 模型 cosyvoice-v2，音色 longxiaochun_v2
    synthesizer = SpeechSynthesizer(
        model="cosyvoice-v2",
        voice="longxiaochun_v2",
        format=AudioFormat.MP3_22050HZ_MONO_256KBPS,
    )
    # 同步调用
    audio_bytes = synthesizer.call(text)
    return audio_bytes


# ──────────────────────────────────────────────
# 路由
# ──────────────────────────────────────────────

@app.route("/")
def index():
    """渲染语音问答前端页面。"""
    return render_template("voice_index.html")


@app.route("/ask", methods=["POST"])
def ask():
    """
    问答接口。

    请求体 JSON：
      {"question": "高血压患者应该注意什么？"}

    返回 JSON：
      {
        "success": true,
        "text_answer": "...",        # DeepSeek 文字回答
        "audio_base64": "..."        # CosyVoice 合成语音 (MP3 Base64)
      }
    """
    # ── 校验 ──
    if not request.is_json:
        return jsonify({"success": False, "error": "请求体必须是 JSON 格式"}), 400

    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"success": False, "error": "请输入问题"}), 400

    # ── 1. DeepSeek 获取回答 ──
    try:
        llm = get_llm()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
        response = llm.invoke(messages)
        text_answer = response.content.strip()
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"DeepSeek 调用失败：{str(e)}",
        }), 500

    # ── 2. CosyVoice 合成语音 ──
    tts_ok = False
    audio_base64 = ""
    try:
        audio_bytes = synthesize_speech(text_answer)
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
        tts_ok = True
    except Exception as e:
        print(f"[WARN] CosyVoice 语音合成失败：{e}")
        import traceback
        traceback.print_exc()

    return jsonify({
        "success": True,
        "text_answer": text_answer,
        "audio_base64": audio_base64,
        "tts_ok": tts_ok,
    })


@app.route("/health", methods=["GET"])
def health():
    """健康检查。"""
    has_deepseek = bool(DEEPSEEK_API_KEY) and DEEPSEEK_API_KEY != "your_deepseek_api_key_here"
    has_dashscope = bool(DASHSCOPE_API_KEY) and DASHSCOPE_API_KEY != "your_dashscope_api_key_here"
    return jsonify({
        "status": "ok",
        "deepseek_configured": has_deepseek,
        "cosyvoice_configured": has_dashscope,
    })


# ──────────────────────────────────────────────
# 启动
# ──────────────────────────────────────────────

if __name__ == "__main__":
    has_deepseek = bool(DEEPSEEK_API_KEY) and DEEPSEEK_API_KEY != "your_deepseek_api_key_here"
    has_dashscope = bool(DASHSCOPE_API_KEY) and DASHSCOPE_API_KEY != "your_dashscope_api_key_here"

    print("[CardioAI] 语音问答助手启动中...")
    print(f"   DeepSeek API: {'[OK] 已配置' if has_deepseek else '[WARN] 未配置'}")
    print(f"   CosyVoice API: {'[OK] 已配置' if has_dashscope else '[WARN] 未配置'}")
    print(f"   启动地址：http://127.0.0.1:5001")
    print(f"   POST 接口：http://127.0.0.1:5001/ask")

    app.run(host="0.0.0.0", port=5001, debug=False)
