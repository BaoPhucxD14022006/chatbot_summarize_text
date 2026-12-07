"""AI Service module for LLM summarization and Agentic RAG Pipeline."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.agent.orchestrator import AgentOrchestrator
from src.agent.schemas import AgentState, AgentStepLog
from src.document_processor import DocumentProfile, iter_fast_chunks
from src.vector_service import VectorDatabase


class NvidiaLLMService:
    """Service wrapping NVIDIA LLM endpoints for summarization and Agentic RAG QA."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
        vectordb: Optional[VectorDatabase] = None,
        subagent_models: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initializes NVIDIA LLM Service with optional multi-model subagents."""
        self.api_key = api_key or Config.NVIDIA_API_KEY
        if not self.api_key:
            raise ValueError("LỖI: Chưa tìm thấy NVIDIA_API_KEY trong file .env!")

        self.base_url = Config.NVIDIA_BASE_URL
        self.model_name = model_name or Config.NVIDIA_MODEL_NAME
        self.temperature = temperature
        self.subagent_models = subagent_models

        # Initialize LLM & Output Parser
        self.llm = ChatNVIDIA(
            model=self.model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
        )
        self.parser = StrOutputParser()

        # Compile Prompt Templates
        self.summarize_single_prompt = ChatPromptTemplate.from_messages([
            ("system", Prompt.SUMMARIZE_SINGLE_PROMPT)
        ])
        self.summarize_total_prompt = ChatPromptTemplate.from_messages([
            ("system", Prompt.SUMMARIZE_TOTAL_PROMPT)
        ])
        self.retrieve_prompt = ChatPromptTemplate.from_messages([
            ("system", Prompt.RETRIEVE_PROMPT)
        ])

        # Pre-build Chains
        self._single_chunk_chain = (
            self.summarize_single_prompt | self.llm | self.parser
        )
        self._total_summary_chain = (
            self.summarize_total_prompt | self.llm | self.parser
        )

        # Vector Database & Retriever (lazy-loaded if not injected)
        self._vectordb = vectordb
        self._retriever: Optional[VectorStoreRetriever] = None
        self._agent: Optional[AgentOrchestrator] = None

    @property
    def vectordb(self) -> VectorDatabase:
        """Lazily initializes and returns the VectorDatabase instance."""
        if self._vectordb is None:
            self._vectordb = VectorDatabase(api_key=self.api_key)
        return self._vectordb

    @property
    def retrieve(self) -> VectorStoreRetriever:
        """Provides access to the configured vector retriever."""
        if self._retriever is None:
            self._retriever = self.vectordb.as_retriever(
                k=Config.RETRIEVER_K,
                score_threshold=Config.RETRIEVER_SCORE_THRESHOLD,
            )
        return self._retriever

    @property
    def agent(self) -> AgentOrchestrator:
        """Lazily initializes the AgentOrchestrator instance."""
        if self._agent is None:
            self._agent = AgentOrchestrator(
                api_key=self.api_key,
                model_name=self.model_name,
                vector_db=self.vectordb,
                subagent_models=self.subagent_models,
            )
        return self._agent

    def ask_agent(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        doc_profile: Optional[DocumentProfile] = None,
        on_step: Optional[Callable[[AgentStepLog], None]] = None,
    ) -> AgentState:
        """Executes the full Agentic RAG Pipeline (Steps 1 to 7)."""
        return self.agent.run(
            user_query=user_query,
            chat_history=chat_history,
            doc_profile=doc_profile,
            on_step=on_step,
        )

    def summarize_single_chunk(self, chunk_text: str) -> str:
        """Summarizes a single section of text."""
        cleaned_text = chunk_text.strip()
        if not cleaned_text:
            return ""
        return self._single_chunk_chain.invoke({"chunk_text": cleaned_text})

    def stream_summarize_single_chunk(self, chunk_text: str) -> Iterator[str]:
        """Streams summary tokens for a single section of text."""
        cleaned_text = chunk_text.strip()
        if not cleaned_text:
            return
        for piece in self._single_chunk_chain.stream({"chunk_text": cleaned_text}):
            if piece:
                yield str(piece)

    def stream_summarize_document(
        self,
        text: str,
        fast_path_max_chars: Optional[int] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        max_workers: Optional[int] = None,
    ) -> Iterator[str]:
        """Streams document summary progressively with Fast-Path and Producer-Consumer chunking."""
        cleaned = text.strip()
        if not cleaned:
            return

        fast_limit = (
            fast_path_max_chars
            if fast_path_max_chars is not None
            else Config.SUMMARY_FAST_PATH_MAX_CHARS
        )
        if len(cleaned) <= fast_limit:
            yield from self.stream_summarize_single_chunk(cleaned)
            return

        chunk_gen = iter_fast_chunks(
            cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        first_chunk = next(chunk_gen, None)
        if first_chunk is None:
            return

        workers = max(
            1, max_workers if max_workers is not None else Config.SUMMARY_MAX_WORKERS
        )
        section_summaries: List[str] = []

        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending: deque[Tuple[int, Future[str]]] = deque()
            next_idx = 2

            def _enqueue_up_to_capacity() -> None:
                nonlocal next_idx
                while len(pending) < workers:
                    nxt_chunk = next(chunk_gen, None)
                    if nxt_chunk is None:
                        break
                    fut = executor.submit(self.summarize_single_chunk, nxt_chunk)
                    pending.append((next_idx, fut))
                    next_idx += 1

            # Start summarizing upcoming chunks immediately while Chunk 1 streams live
            _enqueue_up_to_capacity()

            yield "#### Phần 1\n\n"
            chunk1_parts: List[str] = []
            for token in self.stream_summarize_single_chunk(first_chunk):
                chunk1_parts.append(token)
                yield token
            chunk1_summary = "".join(chunk1_parts).strip()
            if chunk1_summary:
                section_summaries.append(chunk1_summary)

            while pending:
                idx, fut = pending.popleft()
                sec_summary = fut.result().strip()
                _enqueue_up_to_capacity()
                if sec_summary:
                    section_summaries.append(sec_summary)
                    yield f"\n\n#### Phần {idx}\n\n{sec_summary}"

        if len(section_summaries) > 1:
            yield "\n\n---\n\n### Tổng Kết Toàn Cục\n\n"
            consolidated_input = "\n\n".join(section_summaries)
            for piece in self._total_summary_chain.stream({"final_text": consolidated_input}):
                if piece:
                    yield str(piece)

    def summarize_total_chunks(
        self,
        chunks_list_text: List[str],
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """Summarizes multiple chunks concurrently (preserving order) and consolidates them."""
        valid_chunks = [c for c in chunks_list_text if c and c.strip()]
        if not valid_chunks:
            return ""

        if len(valid_chunks) == 1:
            if on_progress:
                on_progress(1, 1)
            return self.summarize_single_chunk(valid_chunks[0])

        total = len(valid_chunks)
        ordered_summaries: List[Optional[str]] = [None] * total
        workers = min(max(1, Config.SUMMARY_MAX_WORKERS), total)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_idx = {
                executor.submit(self.summarize_single_chunk, chunk_text): idx
                for idx, chunk_text in enumerate(valid_chunks)
            }
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                ordered_summaries[idx] = future.result()
                completed += 1
                if on_progress:
                    on_progress(completed, total)

        summaries = [s for s in ordered_summaries if s]
        if not summaries:
            return ""
        if len(summaries) == 1:
            return summaries[0]

        consolidated_input = "\n\n".join(summaries)
        return self._total_summary_chain.invoke({"final_text": consolidated_input})

    def retrieve_with_sources(self, question: str) -> Dict[str, Any]:
        """Legacy direct RAG retrieval with source list."""
        docs: List[Document] = self.retrieve.invoke(question)
        context_text = "\n\n---\n\n".join(
            [doc.page_content for doc in docs]
        ) if docs else "Không tìm thấy dữ liệu liên quan trong tài liệu."

        prompt_val = self.retrieve_prompt.invoke(
            {"context": context_text, "question": question}
        )
        response_msg = self.llm.invoke(prompt_val)
        answer = self.parser.invoke(response_msg)

        return {
            "answer": answer,
            "sources": docs,
            "context": context_text,
        }

    def retrieve_response(self, question: str) -> str:
        """Retrieves relevant context and answers a question (RAG)."""
        result = self.retrieve_with_sources(question)
        return result["answer"]

    def stream_chat(self, prompt: str) -> Iterator[str]:
        """Streams generic chat response."""
        for chunk in self.llm.stream(prompt):
            if chunk.content:
                yield str(chunk.content)


# Alias for backward compatibility
NVIDIA_LLM_service = NvidiaLLMService
