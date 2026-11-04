"""Step [3]: Hybrid Retrieval and Evidence Pool coordinator module."""

from typing import Dict, List, Optional
from langchain_core.documents import Document
from config import AgentConfig
from src.agent.schemas import RewriteOutput
from src.document_processor import DocumentChunk
from src.vector_service import VectorDatabase


class HybridRetrieverCoordinator:
    """Coordinates multi-query hybrid retrieval and populates the cumulative evidence pool."""

    def __init__(self, vector_db: VectorDatabase) -> None:
        """Initializes coordinator with the VectorDatabase instance."""
        self.vector_db = vector_db

    def retrieve(
        self,
        rewrite: RewriteOutput,
        existing_pool: Optional[Dict[str, DocumentChunk]] = None,
        top_k: int = AgentConfig.RERANK_TOP_K,
    ) -> Dict[str, DocumentChunk]:
        """Performs hybrid retrieval across standalone and sub-queries, merging into evidence pool."""
        pool: Dict[str, DocumentChunk] = dict(existing_pool) if existing_pool else {}

        queries_to_run = list(rewrite.sub_queries)
        if rewrite.standalone_query not in queries_to_run:
            queries_to_run.insert(0, rewrite.standalone_query)

        candidate_docs: List[Document] = []
        seen_keys = set()

        for q in queries_to_run:
            results = self.vector_db.hybrid_search_rrf(
                query=q,
                bm25_keywords=rewrite.bm25_keywords,
                dense_top_k=AgentConfig.DENSE_TOP_K,
                bm25_top_k=AgentConfig.BM25_TOP_K,
            )
            for d in results:
                cid = d.metadata.get("chunk_id") or d.page_content[:80]
                if cid not in seen_keys:
                    seen_keys.add(cid)
                    candidate_docs.append(d)

        # Rerank across all aggregated candidates using the primary standalone query
        reranked_docs = self.vector_db.rerank(
            query=rewrite.standalone_query,
            documents=candidate_docs,
            top_k=top_k,
        )

        # Add to cumulative evidence pool
        for idx, doc in enumerate(reranked_docs, start=1):
            chunk_id = doc.metadata.get("chunk_id", f"C{len(pool) + 1}")
            source = doc.metadata.get("source", "Tài liệu")
            page = doc.metadata.get("page", 1)

            if chunk_id not in pool:
                pool[chunk_id] = DocumentChunk(
                    chunk_id=chunk_id,
                    content=doc.page_content,
                    source=source,
                    page=page,
                    metadata=doc.metadata,
                )

        return pool

