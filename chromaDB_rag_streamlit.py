import os
import torch
import chromadb
import streamlit as st
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 페이지 및 기본 설정
# =========================
st.set_page_config(
    page_title="한양여자대학교 학칙 AI 검색",
    page_icon="🎓",
    layout="centered",
)

load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"  # 임베딩 모델
PERSIST_DIR      = "./mychroma"                   # 레포지토리 내 mychroma 폴더 경로
COLLECTION_NAME  = "HYWU-RuleDocuments"           # 기존 컬렉션 이름
TOP_K            = 3                              # 검색 시 가져올 유사 문서 개수
LLM_MODEL        = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
    # "If unsure, say '모르겠습니다'. 간결하게 요약을 먼저 말해주고, 조건이 있다면 조건별로 설명해 주세요."
)


def get_secret(key: str, default: str = None) -> str:
    """Streamlit Cloud Secrets 우선, 없으면 로컬 환경변수(.env)에서 로드"""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


# =========================
# 1) HuggingFace 임베딩 모델 로드 (캐싱)
# =========================
@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중입니다...")
def load_embed_model():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    embed_model.eval()
    return tokenizer, embed_model


tokenizer, embed_model = load_embed_model()


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (기존 방식 그대로: last_hidden_state mean pooling)"""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()  # chromadb는 list[float]를 받음


# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (캐싱)
# =========================
@st.cache_resource(show_spinner="학칙 데이터베이스를 불러오는 중입니다...")
def load_collection():
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    return chroma_client.get_collection(name=COLLECTION_NAME)


collection = load_collection()


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],  # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


# =========================
# 4) LLM 클라이언트 (OpenAI 호환 게이트웨이)
# =========================
@st.cache_resource
def load_client():
    api_key = get_secret("OPENAI_API_KEY")
    base_url = get_secret("BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    return OpenAI(api_key=api_key, base_url=base_url)


client = load_client()


# =========================
# 5) RAG 실행 함수
# =========================
def rag_chain(question: str) -> tuple[str, list[dict]]:
    # (1) 유사 문서 검색
    docs = retrieve(question)
    context = "\n".join(d["content"] for d in docs)

    # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]

    # (3) LLM 호출
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    answer = response.choices[0].message.content
    return answer, docs


# =========================
# 6) Web UI (Hanyang Blue 테마)
# =========================
st.markdown(
    """
    <style>
        /* Hanyang Blue 포인트 컬러 */
        :root {
            --hy-blue: #0E4A84;
            --hy-blue-light: #EBF2F8;
            --hy-blue-hover: #093560;
        }
        /* 상단 헤더 배너 */
        .hy-header {
            background-color: #0E4A84;
            color: white;
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
        }
        .hy-header h2 {
            margin: 0;
            font-size: 1.45rem;
            color: white;
        }
        .hy-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.92rem;
            color: #D6E4F0;
        }
        /* 사이드바 버튼 스타일 */
        div.stButton > button {
            border: 1px solid #0E4A84;
            color: #0E4A84;
            background-color: white;
            border-radius: 8px;
            width: 100%;
            text-align: left;
            transition: all 0.2s ease;
        }
        div.stButton > button:hover {
            background-color: #0E4A84;
            color: white;
            border-color: #0E4A84;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 헤더 영역
st.markdown(
    """
    <div class="hy-header">
        <h2>🎓 한양여자대학교 학칙 AI 도우미</h2>
        <p>궁금한 학칙 규정을 질문하면 관련 조항을 찾아 답변해 드립니다.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 사이드바: 안내 및 예시 질문
with st.sidebar:
    st.markdown("### 📌 서비스 안내")
    st.caption(f"• 모델: `{LLM_MODEL}`\n• 등록된 학칙 문서: `{collection.count()}건`")
    st.divider()

    st.markdown("### 💡 자주 묻는 질문")
    example_questions = [
        "휴학 기간은 최대 몇 년까지 가능한가요?",
        "졸업에 필요한 이수 학점 기준을 알려주세요.",
        "장학금 수혜 조건이 어떻게 되나요?",
        "재입학 신청 자격은 어떻게 되나요?",
    ]
    selected_example = None
    for q in example_questions:
        if st.button(q, key=f"ex_{q}"):
            selected_example = q

    st.divider()
    if st.button("🗑️ 대화 기록 초기화"):
        st.session_state.messages = []
        st.rerun()

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "안녕하세요! 한양여자대학교 학칙 AI 도우미입니다. 휴학, 졸업 요건, 성적, 장학금 등 궁금한 학칙 내용을 물어보세요.",
            "docs": [],
        }
    ]

# 기존 대화 출력
for msg in st.session_state.messages:
    avatar = "🎓" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("docs"):
            with st.expander("📚 참고한 학칙 내용 보기"):
                for i, d in enumerate(msg["docs"], 1):
                    st.markdown(f"**[참고 {i}]** (유사도 거리: `{d['distance']:.4f}`)")
                    st.caption(d["content"])

# 사용자 입력 처리 (채팅창 입력 또는 사이드바 예시 버튼 클릭)
user_input = st.chat_input("학칙에 대해 궁금한 내용을 입력하세요...")
prompt = selected_example or user_input

if prompt:
    # 사용자 메시지 표시 및 저장
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # AI 답변 생성
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("학칙을 검색하고 답변을 생성하는 중입니다..."):
            try:
                answer, docs = rag_chain(prompt)
                st.markdown(answer)
                if docs:
                    with st.expander("📚 참고한 학칙 내용 보기"):
                        for i, d in enumerate(docs, 1):
                            st.markdown(f"**[참고 {i}]** (유사도 거리: `{d['distance']:.4f}`)")
                            st.caption(d["content"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "docs": docs}
                )
            except Exception as e:
                error_msg = f"답변 생성 중 오류가 발생했습니다: `{e}`"
                st.error(error_msg)