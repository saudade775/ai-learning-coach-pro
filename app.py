import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import re
import uuid
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredPowerPointLoader, \
    UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from llm_client import PLATFORM_CONFIG, safe_invoke, get_embeddings, get_ollama_models
from database import (
    init_db, save_profile, load_profile, has_profile,
    save_message, load_messages, clear_messages,
    save_file, load_files, delete_file,
    save_memory, load_memories,
    save_api_config, load_api_config,
    count_messages_last_7_days, count_files_last_7_days,
    count_study_days
)

st.set_page_config(page_title="AI 学习陪跑顾问", page_icon="🧭", layout="centered")

# 全局样式 (保持你的深色主题不变)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #0E1117 !important; color: #FAFAFA !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div, div[data-testid="stSidebarContent"] { background-color: #0E1117 !important; color: #FAFAFA !important; border-color: #1E232B !important; }
section[data-testid="stSidebar"] * { color: #FAFAFA !important; }
section[data-testid="stSidebar"] button { background-color: #1E232B !important; border: 1px solid #2A2F3A !important; border-radius: 10px !important; }
section[data-testid="stSidebar"] button:hover { border-color: #4F8BF9 !important; background-color: #232A35 !important; }
.stMarkdown, .stText, p, h1, h2, h3, h4, li, span, label { color: #FAFAFA !important; }
.stButton > button { border-radius: 10px; border: 1px solid #2A2F3A; background-color: #1E232B; color: #FAFAFA; }
.stButton > button:hover { transform: translateY(-1px); border-color: #4F8BF9; }
.stChatMessage { border-radius: 16px; border: 1px solid #1E232B; background-color: #161B22 !important; }
.stTextInput > div > div > input, .stChatInput textarea, input, textarea { border-radius: 10px; background-color: #1E232B !important; color: #FAFAFA !important; border: 1px solid #2A2F3A !important; }
div[data-baseweb="select"] > div, div[data-baseweb="popover"], div[role="listbox"] { background-color: #1E232B !important; color: #FAFAFA !important; }
div[data-testid="stVerticalBlockBorderWrapper"], section[data-testid="stFileUploaderDropzone"], details { background-color: #161B22 !important; border-color: #1E232B !important; }
.block-container { max-width: 900px; padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='text-align: center; color: #4F8BF9; font-size: 2.2rem; margin-bottom: 0;'>🧭 AI 学习陪跑顾问</h1>",
    unsafe_allow_html=True)


# ==========================================
# 用户隔离：通过昵称生成专属数据空间
# ==========================================
def clean_uid(s):
    return re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]", "", s)[:20]


def require_user():
    if "user_id" not in st.session_state:
        uid = clean_uid(st.query_params.get("u", ""))
        if uid:
            st.session_state.user_id = uid
        else:
            st.markdown("### 👤 先取个昵称")
            st.caption("昵称只用来区分你的数据，不是密码，请不要使用别人的昵称。")
            name = st.text_input("昵称", max_chars=20)
            if st.button("进入", type="primary") and clean_uid(name):
                uid = clean_uid(name)
                st.session_state.user_id = uid
                st.query_params["u"] = uid
                st.rerun()
            st.stop()


require_user()
init_db()

UPLOAD_DIR = os.path.join("uploads", st.session_state.user_id)
os.makedirs(UPLOAD_DIR, exist_ok=True)

if "messages" not in st.session_state: st.session_state.messages = load_messages()
if "uploader_key" not in st.session_state: st.session_state.uploader_key = 0

# ==========================================
# 欢迎页 & 问卷 (简化略写，保持你原来的逻辑即可)
# ==========================================
if "welcome_done" not in st.session_state: st.session_state.welcome_done = False
if not has_profile() and not st.session_state.welcome_done:
    with st.container(border=True):
        st.markdown("### 👋 欢迎使用\n这是一个**懂你的 AI 学习陪跑系统**。")
    if st.button("✅ 我准备好了，开始", use_container_width=True, type="primary"):
        st.session_state.welcome_done = True;
        st.rerun()
    st.stop()

if not has_profile() and st.session_state.welcome_done:
    with st.form("onboarding_form"):
        identity = st.text_input("我的身份/职业", placeholder="例如：大学生")
        if st.form_submit_button("🚀 开始学习", use_container_width=True, type="primary"):
            save_profile(identity, "", "", "", "")
            st.rerun()
    st.stop()


# ==========================================
# 核心逻辑
# ==========================================
def load_doc(file_path, suffix):
    suffix = suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(file_path).load()
    elif suffix == ".txt":
        return TextLoader(file_path, encoding="utf-8").load()
    elif suffix == ".pptx":
        return UnstructuredPowerPointLoader(file_path).load()
    elif suffix == ".docx":
        return UnstructuredWordDocumentLoader(file_path).load()
    return []


@st.cache_resource
def build_retriever(file_info):
    docs = []
    for path, suffix in file_info:
        try:
            docs.extend(load_doc(path, suffix))
        except Exception:
            pass
    if not docs: return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                              separators=["\n\n", "\n", "。", "！", "？", " ", ""])
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings()

    # 核心修复：每次重建使用独立的 Collection 名，防止旧数据污染
    db = Chroma(collection_name=f"kb_{uuid.uuid4().hex[:8]}", embedding_function=embeddings)
    db.add_documents(chunks)
    return db.as_retriever(search_kwargs={"k": 3})


# ==========================================
# 侧边栏
# ==========================================
with st.sidebar:
    st.markdown(f"### 👤 {st.session_state.user_id} 的学习空间")
    c1, c2 = st.columns(2)
    c1.metric("💬 提问", count_messages_last_7_days());
    c2.metric("🔥 坚持", f"{count_study_days()} 天")

    if st.button("🗑️ 清空对话", use_container_width=True):
        clear_messages();
        st.session_state.messages = [];
        st.rerun()

    # 侧边栏 AI 设置
    with st.expander("⚙️ AI 设置", expanded=True):
        platform_list = list(PLATFORM_CONFIG.keys())
        platform = st.selectbox("选择平台", platform_list, key="platform_select")

        if platform == "Ollama":
            ollama_models = get_ollama_models()
            if not ollama_models:
                st.warning("未检测到本地模型。")
            else:
                st.selectbox("选择本地模型", ollama_models, key="ollama_model_select")
            st.session_state["api_key"] = "ollama"
            st.session_state["model_input"] = st.session_state.get("ollama_model_select", "")
        else:
            api_key_input = st.text_input("API Key", value=st.session_state.get("api_key", ""), type="password")
            st.session_state["api_key"] = api_key_input
            st.session_state["model_input"] = st.text_input("自定义模型名 (可选)", value="")

# ==========================================
# 主界面渲染
# ==========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"): st.write(msg["content"])

# 文件上传区 (加上了动态 Key)
with st.container(border=True):
    uploaded_files = st.file_uploader(
        "📎 上传资料 (PDF/TXT/DOCX) - 注意：文件分析只读每次上传内容，普通提问会在全库检索",
        type=["pdf", "txt", "pptx", "docx"], accept_multiple_files=True,
        key=f"main_uploader_{st.session_state.uploader_key}"
    )

user_question = st.chat_input("今天学了什么？卡在哪了？")

# ==========================================
# 处理交互请求
# ==========================================
if user_question or uploaded_files:
    is_file_analysis = False
    new_file_names = []

    # 1. 文件处理与去重
    if uploaded_files:
        for uf in uploaded_files:
            fp = os.path.join(UPLOAD_DIR, uf.name)
            with open(fp, "wb") as file: file.write(uf.getvalue())
            save_file(uf.name)
            new_file_names.append(uf.name)
        build_retriever.clear()
        st.session_state.uploader_key += 1  # 清空上传框

    if not user_question and uploaded_files:
        is_file_analysis = True
        user_question = "请帮我分析刚刚上传的文件内容。"

    # 2. 检索或全量提取
    context = ""
    retriever = None
    if is_file_analysis:
        # 文件分析：直接读源文件前 6000 字，不走检索
        texts = []
        for fname in new_file_names:
            try:
                docs = load_doc(os.path.join(UPLOAD_DIR, fname), os.path.splitext(fname)[1])
                texts.append(f"【{fname}】\n" + "\n".join(d.page_content for d in docs))
            except Exception as e:
                st.warning(f"读取 {fname} 出错：{e}")
        context = "\n\n".join(texts)[:6000]
    else:
        # 普通提问：走检索
        saved_files = load_files()
        file_info = [(os.path.join(UPLOAD_DIR, f), os.path.splitext(f)[1]) for f in saved_files if
                     os.path.exists(os.path.join(UPLOAD_DIR, f))]
        if file_info: retriever = build_retriever(tuple(file_info))

        if retriever:
            # 核心修复：将上一个问题拼入当前问题，解决指代不清
            prev_user = [m["content"] for m in st.session_state.messages[:-1] if m["role"] == "user"]
            search_query = (prev_user[-1][:200] + " " if prev_user else "") + user_question
            try:
                context = "\n\n".join(r.page_content for r in retriever.invoke(search_query))
            except Exception as e:
                st.warning(f"检索失败：{e}")

    # 3. 显示并保存用户发言
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})
    save_message("user", user_question)

    # 4. 构建 Prompt
    profile = load_profile()
    memories = "\n".join([f"- {m}" for m in load_memories(5)])
    prompt = f"""你是一个 AI 学习陪跑顾问。
【用户档案】{profile['name']} | 状态：{profile['level']}
【历史记忆】{memories}
【知识库资料】{context if context else "无（请基于通用知识回答）"}
【用户问题】{user_question}
【回答规则】具体、可执行。资料有写就按资料答；资料没写请明说，并给出你的通用建议。
"""

    # 5. 获取历史对话 (多轮记忆)
    history = st.session_state.messages[:-1][-6:]  # 取最近6条 (3轮)

    platform = st.session_state.get("platform_select", "DeepSeek")
    api_key = st.session_state.get("api_key", "")
    model_name = st.session_state.get("model_input", "")

    # 6. 流式输出 (模仿打字机效果)
    with st.chat_message("assistant", avatar="🤖"):
        placeholder = st.empty()
        ai_answer, err = safe_invoke(platform, api_key, model_name, prompt, history)
        if err:
            placeholder.error(err)
        else:
            placeholder.write(ai_answer)
            st.session_state.messages.append({"role": "assistant", "content": ai_answer})
            save_message("assistant", ai_answer)

            # 记忆提取
            mem_prompt = f"从对话提炼一句用户长期特征，无则回'无'：{user_question}"
            mem_res, _ = safe_invoke(platform, api_key, model_name, mem_prompt)
            if mem_res and "无" not in mem_res: save_memory(mem_res.strip())

            if context:
                with st.expander("📚 查看参考来源"):
                    st.write(context[:300] + "...")
