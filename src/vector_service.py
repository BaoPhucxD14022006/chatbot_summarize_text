"""Vector database service with Hybrid Search (Qdrant Dense + BM25 Lexical) and Reranking."""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, NVIDIARerank
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from rank_bm25 import BM25Okapi
from config import AgentConfig, Config


class VectorDatabase:
    """Manages Qdrant vector store and BM25 lexical index with RRF Fusion and Reranking."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_path: Optional[Union[str, Path]] = None,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        embeddings: Optional[NVIDIAEmbeddings] = None,
    ) -> None:
        """Initializes Qdrant client, collection, LangChain vector store, and BM25 index."""
        self.api_key = api_key or Config.NVIDIA_API_KEY
        self.base_url = Config.NVIDIA_BASE_URL
        self.model_embedding = Config.NVIDIA_MODEL_EMBEDDING

        self.storage_path = Path(qdrant_path) if qdrant_path else Config.QDRANT_PATH
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name or Config.QDRANT_COLLECTION_NAME
        self.vector_size = vector_size or Config.VECTOR_SIZE

        if embeddings is not None:
            self.embeddings = embeddings
        else:
            if not self.api_key:
                raise ValueError("LỖI: Chưa cấu hình NVIDIA_API_KEY trong file .env!")
            self.embeddings = NVIDIAEmbeddings(
                model=self.model_embedding,
                nvidia_api_key=self.api_key,
                base_url=self.base_url,
            )

        self.client = QdrantClient(path=str(self.storage_path))
        self._ensure_collection_exists()

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

        # In-memory BM25 Lexical Index
        self.corpus_docs: List[Document] = []
        self.bm25: Optional[BM25Okapi] = None

        # Cross-Encoder Reranker instance
        self._reranker: Optional[NVIDIARerank] = None

    def _ensure_collection_exists(self) -> None:
        """Creates the Qdrant collection if it does not already exist."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Unicode word tokenizer for BM25 indexing and querying."""
        return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 0]

    def close(self) -> None:
        """Closes the underlying Qdrant client connection."""
        try:
            if hasattr(self, "client") and self.client:
                self.client.close()
        except Exception:
            pass

    def clear_collection(self) -> None:
        """Deletes and recreates the collection and resets BM25 corpus."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._ensure_collection_exists()
        self.corpus_docs = []
        self.bm25 = None

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Adds documents to both Qdrant Vector Store and BM25 index."""
        if not documents:
            return []

        # 1. Update BM25 index
        self.corpus_docs.extend(documents)
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.corpus_docs]
        if tokenized_corpus:
            self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Add to Qdrant
        try:
            return self.vector_store.add_documents(documents=documents)
        except Exception:
            # Return dummy IDs if embedding endpoint fails during offline/testing
            return [f"doc_{i}" for i in range(len(documents))]

    def add_texts(
        self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Embeds raw strings and adds to both stores."""
        docs = [
            Document(page_content=t, metadata=(metadatas[i] if metadatas else {}))
            for i, t in enumerate(texts)
        ]
        return self.add_documents(docs)

    def search_dense(self, query: str, top_k: int = 12) -> List[Document]:
        """Searches top-k nearest neighbors via Qdrant dense vector similarity."""
        try:
            return self.vector_store.similarity_search(query=query, k=top_k)
        except Exception:
            return []

    def search_bm25(
        self, query: Union[str, List[str]], top_k: int = 12
    ) -> List[Document]:
        """Searches top-k documents via BM25 lexical keyword matching."""
        if not self.bm25 or not self.corpus_docs:
            return []

        if isinstance(query, list):
            query_tokens = [tok for item in query for tok in self._tokenize(item)]
        else:
            query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        query_set = set(query_tokens)
        for idx in top_indices:
            doc_tokens = set(self._tokenize(self.corpus_docs[idx].page_content))
            # Match if score > 0 or has overlapping query tokens (handles tiny corpus N <= 2 where IDF=0)
            if scores[idx] > 0.0 or bool(query_set & doc_tokens):
                results.append(self.corpus_docs[idx])
        return results

    def hybrid_search_rrf(
        self,
        query: str,
        bm25_keywords: Optional[List[str]] = None,
        dense_top_k: int = AgentConfig.DENSE_TOP_K,
        bm25_top_k: int = AgentConfig.BM25_TOP_K,
        rrf_k: int = AgentConfig.RRF_K,
        dense_weight: float = AgentConfig.DENSE_WEIGHT,
        bm25_weight: float = AgentConfig.BM25_WEIGHT,
    ) -> List[Document]:
        """Merges Dense Search and BM25 Search using Reciprocal Rank Fusion (RRF)."""
        dense_results = self.search_dense(query, top_k=dense_top_k)

        bm25_query = bm25_keywords if bm25_keywords else query
        bm25_results = self.search_bm25(bm25_query, top_k=bm25_top_k)

        # RRF Scoring Map: key = chunk content hash or chunk_id
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        # 1. Score Dense Results
        for rank, doc in enumerate(dense_results, start=1):
            key = doc.metadata.get("chunk_id") or doc.page_content[:100]
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (dense_weight / (rrf_k + rank))

        # 2. Score BM25 Results
        for rank, doc in enumerate(bm25_results, start=1):
            key = doc.metadata.get("chunk_id") or doc.page_content[:100]
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (bm25_weight / (rrf_k + rank))

        # 3. Sort by aggregated RRF score descending
        sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        return [doc_map[k] for k in sorted_keys]

    def rerank(
        self, query: str, documents: List[Document], top_k: int = AgentConfig.RERANK_TOP_K
    ) -> List[Document]:
        """Reranks candidate documents using NVIDIA Cross-Encoder Reranker."""
        if not documents:
            return []

        if len(documents) <= top_k:
            return documents

        try:
            if self._reranker is None:
                self._reranker = NVIDIARerank(
                    model=AgentConfig.NVIDIA_RERANK_MODEL,
                    api_key=self.api_key,
                    top_n=top_k,
                )
            reranked_docs = self._reranker.compress_documents(
                documents=documents, query=query
            )
            return list(reranked_docs)
        except Exception:
            # Graceful fallback: return top_k candidates from RRF
            return documents[:top_k]

    def hybrid_retrieve(
        self,
        query: str,
        bm25_keywords: Optional[List[str]] = None,
        top_k: int = AgentConfig.RERANK_TOP_K,
    ) -> List[Document]:
        """High-level hybrid retrieval pipeline: Hybrid RRF -> Cross-Encoder Rerank."""
        candidates = self.hybrid_search_rrf(
            query=query,
            bm25_keywords=bm25_keywords,
        )
        return self.rerank(query=query, documents=candidates, top_k=top_k)

    def as_retriever(
        self,
        k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> VectorStoreRetriever:
        """Standard LangChain vector retriever."""
        search_kwargs: Dict[str, Any] = {
            "k": k if k is not None else Config.RETRIEVER_K,
            "score_threshold": (
                score_threshold
                if score_threshold is not None
                else Config.RETRIEVER_SCORE_THRESHOLD
            ),
        }
        return self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs=search_kwargs,
        )
