"""
engine.py
---------
The main entry point for the hybrid search package.

HybridSearchEngine provides:
    1. ingest_text()       — chunk + embed + store
    2. search()            — pure vector similarity search
    3. search_hybrid()     — vector search + cross-encoder reranking OR keyword search + vector search
    4. ask()               — full RAG: search + rerank + LLM answer
    5. ingest_from_db()    — pull from SQL DB and ingest
"""

import sqlalchemy as sa
from typing import List, Dict, Any, Optional, Literal

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_core.documents import Document

from .chunking import ChunkingManager


# --------------------------------------------------------------------------
# Optional LLM backends — imported lazily so the package works without them
# --------------------------------------------------------------------------

class HybridSearchEngine:
    """
    Plug-and-play hybrid search engine powered by:
        - HuggingFace sentence-transformers (free, local embeddings)
        - PostgreSQL + pgvector (vector storage + keyword search via RRF)
        - HuggingFace local LLM for Q&A (completely free/local)

    Quick start:
        engine = HybridSearchEngine(
            db_url="postgresql+psycopg://user:pass@localhost:5432/mydb"
        )
        engine.ask("What is the refund policy?")
    """

    def __init__(
        self,
        db_url: str,
        collection_name: str = "hybrid_search_docs",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: Optional[str] = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ):
        """
        Args:
            db_url:           PostgreSQL connection string.
                              Format: "postgresql+psycopg://user:pass@host:port/dbname"
            collection_name:  Name of the pgvector collection (creates its own table).
            embedding_model:  HuggingFace model for embeddings (free, runs locally).
                              Default: all-MiniLM-L6-v2 (fast, 384 dims, great quality)
            llm_model:        The HuggingFace model used to generate RAG answers locally.
                              Default: TinyLlama/TinyLlama-1.1B-Chat-v1.0 (runs reasonably on CPU).
                              Set to None to disable answer generation and just return the context.
        """
        # SQLAlchemy URL format handling
        if db_url.startswith("postgresql://"):
            db_url = db_url.replace("postgresql://", "postgresql+psycopg://")
            
        self.db_url = db_url
        self.collection_name = collection_name

        # 1. Load the embedding model (runs on CPU/GPU, no API key needed)
        print(f"[Engine] Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},  # Change to "cuda" if GPU available
            encode_kwargs={"normalize_embeddings": True},  # Cosine similarity
        )

        # 2. Connect to PostgreSQL + pgvector
        #    PGVector auto-creates the collection table if it doesn't exist.
        print(f"[Engine] Connecting to PostgreSQL (collection: {collection_name})")
        self.vector_store = PGVector(
            embeddings=self.embeddings,
            collection_name=collection_name,
            connection=db_url,
            use_jsonb=True,  # Stores metadata as JSONB for fast filtering
        )

        # 3. Semantic + Markdown chunker (shares the embedding model — no double-load)
        self.chunker = ChunkingManager(embedding_model=self.embeddings)

        # 4. LLM (lazy — only instantiated when ask() is called)
        self._llm_model = llm_model
        self._llm = None

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_text(self, text: str, metadata: dict) -> int:
        """
        Chunk, embed, and store a single document.

        Args:
            text:     Raw text content of the page/document.
            metadata: Dict with at least {"url": ..., "title": ...}
                      All keys are stored in pgvector's JSONB metadata column.

        Returns:
            Number of chunks stored.
        """
        use_markdown = self._looks_like_markdown(text)
        chunks: List[Document] = self.chunker.process_text(
            text=text,
            metadata=metadata,
            use_markdown_preprocessing=use_markdown,
            strip_html=True # strips html out before chunking!
        )

        if not chunks:
            print(f"[Engine] Warning: No chunks produced for {metadata.get('url', 'unknown')}")
            return 0

        self.vector_store.add_documents(chunks)
        return len(chunks)

    def ingest_from_db(
        self,
        source_db_url: str,
        table_name: str,
        content_col: str,
        meta_cols: List[str],
    ) -> None:
        """Pull content from any SQL database and ingest it (no delta-sync here)."""
        from ..adapters.sql_adapter import SQLAdapter
        adapter = SQLAdapter(source_db_url)
        rows = adapter.fetch_data(table_name, content_col, meta_cols)
        total = 0
        for row in rows:
            n = self.ingest_text(text=row["text"], metadata=row["metadata"])
            total += n
        print(f"[Engine] DB ingestion complete. {total} chunks stored.")


    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 10,
        unique_by_metadata: Optional[str] = "title"
    ) -> List[Dict[str, Any]]:
        """
        Pure vector similarity search (fast, no reranking).
        Deduplicates chunks so the same article doesn't show up 5 times.
        """
        # Fetch extra so we can filter duplicates
        results = self.vector_store.similarity_search_with_score(query, k=top_k * 5)
        
        formatted_results = []
        seen = set()
        
        for doc, score in results:
            if unique_by_metadata:
                val = doc.metadata.get(unique_by_metadata)
                if val:
                    if val in seen:
                        continue
                    seen.add(val)
                    
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            })
            if len(formatted_results) == top_k:
                break
            
        return formatted_results

    # ------------------------------------------------------------------
    @staticmethod
    def _looks_like_markdown(text: str) -> bool:
        """Heuristic: treat text as markdown if it has common markdown patterns."""
        markers = ["# ", "## ", "### ", "**", "```", "- [", "> "]
        return any(m in text[:2000] for m in markers)