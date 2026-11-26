"""Conversational RAG pipeline: FAISS retrieval + Groq LLM + per-chat memory.

Kept separate from the Telegram code so it can be tested (or reused) on its own.
"""
import os
import threading
import time

from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DB_DIR = os.getenv("DB_DIR", "./faiss_db")  # must match ingest.py
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_HISTORY_MESSAGES = 20  # last 10 turns per chat
TRANSIENT_ERRORS = ("500", "INTERNAL", "429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")

REPHRASE_INSTRUCTION = (
    "Given a chat history and the latest user question which might reference context "
    "in the chat history, formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, just reformulate it or return it as is."
)
ANSWER_INSTRUCTION = (
    "You are a professional customer service AI agent.\n"
    "Answer the user's question using ONLY the retrieved company context provided below. "
    "If the context does not contain enough information to answer, say clearly and politely "
    "that you do not have that information. Do not invent facts.\n"
    "Reply in plain text for a chat app: no Markdown, no asterisks; use '-' for lists.\n\n"
    "Context Documentation:\n{context}"
)


def build_rag_chain(groq_api_key: str):
    """Load the FAISS index and wire retriever + LLM into one conversational chain."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    # The index is created locally by ingest.py, so loading its pickle file is safe.
    vector_store = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=groq_api_key)

    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("system", REPHRASE_INSTRUCTION),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", ANSWER_INSTRUCTION),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    # Rewrites follow-ups like "and how much is it?" into standalone search queries.
    history_aware_retriever = create_history_aware_retriever(llm, retriever, rephrase_prompt)
    answer_chain = create_stuff_documents_chain(llm, answer_prompt)
    return create_retrieval_chain(history_aware_retriever, answer_chain)


class ChatMemory:
    """Thread-safe chat history per chat id, trimmed to the most recent messages."""

    def __init__(self, max_messages: int = MAX_HISTORY_MESSAGES):
        self._max = max_messages
        self._lock = threading.Lock()
        self._sessions: dict[int, list] = {}

    def get(self, chat_id: int) -> list:
        with self._lock:
            return list(self._sessions.get(chat_id, []))

    def append_turn(self, chat_id: int, human_text: str, ai_text: str) -> None:
        with self._lock:
            history = self._sessions.setdefault(chat_id, [])
            history.extend([HumanMessage(content=human_text), AIMessage(content=ai_text)])
            self._sessions[chat_id] = history[-self._max:]

    def reset(self, chat_id: int) -> None:
        with self._lock:
            self._sessions[chat_id] = []


def is_transient(error: Exception) -> bool:
    return any(code in str(error) for code in TRANSIENT_ERRORS)


def invoke_with_retry(chain, payload: dict, max_attempts: int = 3, base_delay: float = 1.5) -> dict:
    """Retry rate-limit and server errors with exponential backoff (1.5s, 3s, ...)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return chain.invoke(payload)
        except Exception as e:
            if not is_transient(e) or attempt == max_attempts:
                raise
            wait_time = base_delay * (2 ** (attempt - 1))
            print(f"[!] Transient API error (attempt {attempt}/{max_attempts}), retrying in {wait_time:.1f}s")
            time.sleep(wait_time)
    raise RuntimeError("unreachable")


def split_text(text: str, max_len: int = 4000) -> list[str]:
    """Split long answers to fit Telegram's 4096-character message limit."""
    chunks = []
    while len(text) > max_len:
        split_at = text.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = max_len
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks
