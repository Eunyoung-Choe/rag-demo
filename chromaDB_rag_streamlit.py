print("ChromaDB + OpenAI API RAG Example")
print("Loading Libraries.... take some time...")

import os
import torch
import chromadb
import streamlit as st
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"  # 임베딩 모델
PERSIST_DIR      = "./mychroma"                   # Streamlit 배포용 상대경로
COLLECTION_NAME  = "HYWU-RuleDocuments"           # 기존 컬렉션 이름
TOP_K            = 3                              # 검색 시 가져올 유사 문서 개수
LLM_MODEL        = "gemini-3.5-flash-lite"        # Gemini 무료 티어 지원 모델

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
    # "If unsure, say '모르겠습니다'. 간결하게 요약을 먼저 말해주고, 조건이 있다면 조건별로 설명해 주세요."
)

# =========================
# 1) HuggingFace 임베딩 모델 로드
#    (기존 인덱스 생성 시 사용한 모델과 반드시 동일해야 함)
#    [수정] Streamlit에서 질문할 때마다 모델이 재로딩되지 않도록 캐싱 처리
# =========================
@st.cache_resource
def load_embed_model():
    print("VectorDB embedding model Loading...")
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tok, model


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
    return vec.tolist()          # chromadb는 list[float]를 받음


# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (langchain 없이 chromadb 직접 사용)
#    [수정] DB 연결도 1회만 실행되도록 캐싱 처리
# =========================
@st.cache_resource
def load_collection():
    print("ChromaDB Loading...")
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"  collection '{COLLECTION_NAME}' : {col.count()} documents")
    return col


collection = load_collection()


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],   # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    # result의 각 값은 "쿼리 개수" 만큼의 이중 리스트 -> [0]만 사용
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
# 4) OpenAI 클라이언트
#    [수정] st.secrets(secrets.toml) 또는 .env에서 Gemini API 키·주소 로드
# =========================
def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


api_key = get_secret("OPENAI_API_KEY")
base_url = get_secret(
    "OPENAI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
)
client = OpenAI(api_key=api_key, base_url=base_url)


# =========================
# 5) RAG 실행 함수
# =========================
def rag_chain(question: str) -> str:
    # (1) 유사 문서 검색
    docs = retrieve(question)
    context = "\n".join(d["content"] for d in docs)

    print("=" * 20, "RAG 검색 결과", "=" * 20)
    print(context)
    # 필요하면 id / metadata / distance 확인
    # for d in docs: print(d["id"], d["metadata"], d["distance"])

    # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]

    print("------------")
    # (3) LLM 호출
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    usage = response.usage
    print(f"input_tokens={usage.prompt_tokens}, "
          f"output_tokens={usage.completion_tokens}, "
          f"total_tokens={usage.total_tokens}")
    print("------------")

    return response.choices[0].message.content


# =========================
# 6) 실행 (Streamlit 화면 UI 추가)
# =========================
st.title("한양여자대학교 학칙 규정 챗봇")

if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 내용 화면에 표시
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자 질문 입력창
if q := st.chat_input("질문을 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하는 중입니다..."):
            answer = rag_chain(q)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})