"""FAISS vector store, retriever, and LCEL RAG chain with chat memory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from data_analysis import build_knowledge_documents, load_and_prepare_data
from prompts import RAG_PROMPT

load_dotenv()

FAISS_INDEX_DIR = Path(__file__).parent / "faiss_index"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def _source_fingerprint() -> str:
    """Fingerprint source data and analysis logic used to build the knowledge base."""
    project_root = Path(__file__).parent
    data_path = project_root / "data" / "sales_data.csv"
    analysis_path = project_root / "data_analysis.py"
    data_stat = data_path.stat()
    analysis_stat = analysis_path.stat()
    return (
        f"{data_stat.st_mtime}:{data_stat.st_size}:"
        f"{analysis_stat.st_mtime}:{analysis_stat.st_size}"
    )


def _index_is_current(persist_dir: Path = FAISS_INDEX_DIR) -> bool:
    manifest_file = persist_dir / "manifest.txt"
    if not manifest_file.exists():
        return False
    return manifest_file.read_text().strip() == _source_fingerprint()


def _write_index_manifest(persist_dir: Path = FAISS_INDEX_DIR) -> None:
    persist_dir.mkdir(parents=True, exist_ok=True)
    (persist_dir / "manifest.txt").write_text(_source_fingerprint())


class InMemoryChatHistory(BaseChatMessageHistory):
    """Simple in-memory chat history store."""

    def __init__(self) -> None:
        self.messages: list = []

    def add_message(self, message) -> None:
        self.messages.append(message)

    def clear(self) -> None:
        self.messages.clear()


_session_histories: dict[str, InMemoryChatHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Return chat history for a Streamlit session."""
    if session_id not in _session_histories:
        _session_histories[session_id] = InMemoryChatHistory()
    return _session_histories[session_id]


def clear_session_history(session_id: str) -> None:
    """Clear chat memory for a session."""
    if session_id in _session_histories:
        _session_histories[session_id].clear()


def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        category = doc.metadata.get("category", "general")
        sections.append(f"[{category}] {doc.page_content}")
    return "\n\n".join(sections)


def _prioritize_docs(docs: list[Document], query: str) -> list[Document]:
    """Surface satisfaction documents first for satisfaction/segment questions."""
    query_lower = query.lower()
    if not any(term in query_lower for term in ("satisfaction", "segment")):
        return docs
    satisfaction_docs = [d for d in docs if d.metadata.get("category") == "satisfaction"]
    other_docs = [d for d in docs if d.metadata.get("category") != "satisfaction"]
    return satisfaction_docs + other_docs


def retrieve_documents(retriever, query: str) -> list[Document]:
    """Retrieve and re-order documents for a user query."""
    docs = retriever.invoke(query)
    return _prioritize_docs(docs, query)


def build_vector_store(
    documents: list[Document] | None = None,
    persist_dir: Path = FAISS_INDEX_DIR,
    force_rebuild: bool = False,
) -> FAISS:
    """Build or load a persisted FAISS index from analysis documents."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to the .env file.")

    embeddings = OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL, api_key=api_key)
    index_file = persist_dir / "index.faiss"
    store_file = persist_dir / "index.pkl"

    if not force_rebuild and _index_is_current(persist_dir) and index_file.exists() and store_file.exists():
        return FAISS.load_local(
            str(persist_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if documents is None:
        df = load_and_prepare_data()
        documents = build_knowledge_documents(df)

    vector_store = FAISS.from_documents(documents, embeddings)
    persist_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(persist_dir))
    _write_index_manifest(persist_dir)
    return vector_store


def create_retriever(
    vector_store: FAISS | None = None,
    search_k: int = 4,
) -> Callable:
    """Create a retriever from the FAISS vector store."""
    if vector_store is None:
        vector_store = build_vector_store()
    return vector_store.as_retriever(search_kwargs={"k": search_k})


def create_rag_chain(
    retriever=None,
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.1,
) -> RunnableWithMessageHistory:
    """Build an LCEL RAG chain with chat memory."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to the .env file.")

    if retriever is None:
        retriever = create_retriever()

    llm = ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)

    def retrieve_context(inputs: dict) -> str:
        docs = retrieve_documents(retriever, inputs["input"])
        return _format_docs(docs)

    rag_chain = (
        RunnablePassthrough.assign(context=retrieve_context)
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )


def ask_question(
    chain: RunnableWithMessageHistory,
    question: str,
    session_id: str = "default",
) -> str:
    """Invoke the RAG chain for a single user question."""
    response = chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    )
    return response
