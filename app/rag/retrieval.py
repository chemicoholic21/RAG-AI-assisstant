# Hybrid retrieval: dense (ChromaDB) + sparse (BM25) with RRF fusion.
# Tried dense-only first but kept missing exact product codes and version numbers.
# BM25 alone was too keyword-dependent. RRF k=60 is standard, didn't tune it.

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
import numpy as np

from app.config import get_settings
from app.rag.embeddings import get_embedding_service, embed_single, embed_batch
from app.rag.ingestion import DocumentChunk, get_ingestion_service
from app.utils.logger import logger
from app.utils.metrics import track_latency


@dataclass
class RetrievedChunk:
    """Chunk with RRF score and optional rerank info."""
    text: str
    raw_text: str
    metadata: Dict[str, Any]
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    rerank_rank: Optional[int] = None

    @property
    def source_file(self) -> str:
        return self.metadata.get("source_file", "unknown")

    @property
    def section_heading(self) -> Optional[str]:
        return self.metadata.get("section_heading")


class VectorStore:
    """Thin wrapper around ChromaDB. Handles embedding storage + cosine search."""

    def __init__(self):
        settings = get_settings()
        persist_dir = Path(settings.CHROMA_PERSIST_DIR)
        persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False)
        )

        self.collection_name = "knowledge_base"
        self._collection = None

    @property
    def collection(self):
        """Lazy init - warms up embeddings on first access."""
        if self._collection is None:
            _ = get_embedding_service()  # preload model

            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
        return self._collection

    def clear(self) -> None:
        """Clear the existing collection and create a new one."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(
                "Cleared existing collection",
                event_type="vector_store_clear",
                collection=self.collection_name
            )
        except Exception:
            pass  # Collection might not exist

        self._collection = None

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Batch embed and store. Returns count."""
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = embed_batch(texts)
        ids = [chunk.metadata["chunk_id"] for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        documents = texts

        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

        logger.info(
            f"Added {len(chunks)} chunks to vector store",
            event_type="vector_store_add",
            chunk_count=len(chunks)
        )

        return len(chunks)

    def query(self, query_text: str, top_k: int = 5) -> List[Tuple[str, Dict[str, Any], float]]:
        """Returns (text, metadata, distance) tuples."""
        query_embedding = embed_single(query_text)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append((
                results["documents"][0][i],
                results["metadatas"][0][i],
                results["distances"][0][i]
            ))

        return formatted

    def count(self) -> int:
        """Get the number of chunks in the store."""
        return self.collection.count()

    def is_healthy(self) -> bool:
        """Check if the vector store is healthy."""
        try:
            self.collection.count()
            return True
        except Exception:
            return False


class BM25Index:
    """
    BM25 sparse index with pickle persistence.

    TODO: swap this for Elasticsearch before prod - pickle is fragile
    and doesn't scale. Works fine for <100k docs though.
    """

    def __init__(self, persist_path: Optional[Path] = None):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []

        if persist_path is None:
            settings = get_settings()
            self.persist_path = Path(settings.CHROMA_PERSIST_DIR) / "bm25_index.pkl"
        else:
            self.persist_path = persist_path
        self._load_from_disk()

    def _load_from_disk(self) -> bool:
        """Load pickled index if exists."""
        if not self.persist_path.exists():
            return False

        try:
            with open(self.persist_path, 'rb') as f:
                data = pickle.load(f)

            self.documents = data['documents']
            self.metadatas = data['metadatas']
            self.bm25 = data['bm25']

            logger.info(
                f"Loaded BM25 index from disk with {len(self.documents)} documents",
                event_type="bm25_loaded_from_disk",
                document_count=len(self.documents)
            )
            return True

        except Exception as e:
            logger.warning(
                f"Failed to load BM25 index from disk: {str(e)}",
                event_type="bm25_load_error",
                error=str(e)
            )
            return False

    def _save_to_disk(self) -> bool:
        if self.bm25 is None:
            return False

        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                'documents': self.documents,
                'metadatas': self.metadatas,
                'bm25': self.bm25
            }

            with open(self.persist_path, 'wb') as f:
                pickle.dump(data, f)

            logger.info(
                f"Saved BM25 index to disk with {len(self.documents)} documents",
                event_type="bm25_saved_to_disk",
                document_count=len(self.documents),
                path=str(self.persist_path)
            )
            return True

        except Exception as e:
            logger.error(
                f"Failed to save BM25 index to disk: {str(e)}",
                event_type="bm25_save_error",
                error=str(e)
            )
            return False

    def build(self, chunks: List[DocumentChunk]) -> None:
        """Build index and save to disk."""
        if not chunks:
            return

        self.documents = [chunk.text for chunk in chunks]
        self.metadatas = [chunk.metadata for chunk in chunks]

        # FIXME: whitespace tokenization is naive - should use proper tokenizer
        # but it's fast and works ok for english text
        tokenized_docs = [doc.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self._save_to_disk()

        logger.info(
            f"Built BM25 index with {len(chunks)} documents",
            event_type="bm25_index_built",
            document_count=len(chunks)
        )

    def query(self, query_text: str, top_k: int = 5) -> List[Tuple[str, Dict[str, Any], float]]:
        if self.bm25 is None or not self.documents:
            return []

        tokenized_query = query_text.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include if there's some match
                results.append((
                    self.documents[idx],
                    self.metadatas[idx],
                    float(scores[idx])
                ))

        return results

    def is_built(self) -> bool:
        """Check if the index is built."""
        return self.bm25 is not None


class HybridRetriever:
    """Dense + BM25 with RRF fusion. Optionally reranks with cross-encoder."""

    RRF_K = 60  # standard constant, didn't tune

    def __init__(self):
        self.vector_store = VectorStore()
        self.bm25_index = BM25Index()
        settings = get_settings()
        self.top_k = settings.TOP_K_RETRIEVAL

    def ingest_documents(self, knowledge_base_dir: Path) -> int:
        """Clear and re-ingest all docs. Returns chunk count."""
        self.vector_store.clear()

        ingestion_service = get_ingestion_service()
        chunks = ingestion_service.load_directory(knowledge_base_dir)

        if not chunks:
            logger.warning(
                "No chunks to ingest",
                event_type="ingestion_empty"
            )
            return 0

        self.vector_store.add_chunks(chunks)
        self.bm25_index.build(chunks)

        return len(chunks)

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[str, Dict[str, Any], float]],
        bm25_results: List[Tuple[str, Dict[str, Any], float]],
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """RRF: score = sum(1/(rank + k)). Docs in both lists get boosted."""
        chunk_scores: Dict[str, Dict[str, Any]] = {}

        for rank, (text, metadata, distance) in enumerate(dense_results):
            chunk_id = metadata.get("chunk_id", text[:50])
            rrf_score = 1.0 / (rank + 1 + self.RRF_K)

            chunk_scores[chunk_id] = {
                "text": text,
                "metadata": metadata,
                "rrf_score": rrf_score,
                "dense_rank": rank + 1,
                "bm25_rank": None
            }

        for rank, (text, metadata, score) in enumerate(bm25_results):
            chunk_id = metadata.get("chunk_id", text[:50])
            rrf_score = 1.0 / (rank + 1 + self.RRF_K)

            if chunk_id in chunk_scores:
                chunk_scores[chunk_id]["rrf_score"] += rrf_score  # boost for appearing in both
                chunk_scores[chunk_id]["bm25_rank"] = rank + 1
            else:
                chunk_scores[chunk_id] = {
                    "text": text,
                    "metadata": metadata,
                    "rrf_score": rrf_score,
                    "dense_rank": None,
                    "bm25_rank": rank + 1
                }

        final_top_k = top_k or self.top_k
        sorted_chunks = sorted(
            chunk_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )[:final_top_k]

        results = []
        for chunk_data in sorted_chunks:
            text = chunk_data["text"]
            # strip the "[Doc: ...] " prefix we added during ingestion
            raw_text = text
            if text.startswith("[Doc:") and "] " in text:
                raw_text = text[text.find("] ") + 2:]

            results.append(RetrievedChunk(
                text=text,
                raw_text=raw_text,
                metadata=chunk_data["metadata"],
                score=chunk_data["rrf_score"],
                dense_rank=chunk_data["dense_rank"],
                bm25_rank=chunk_data["bm25_rank"]
            ))

        return results

    @track_latency("retrieval")
    async def retrieve(self, query: str, use_reranker: bool = True) -> List[RetrievedChunk]:
        """
        Two-stage retrieval: RRF for recall, reranker for precision.
        """
        # grab extra candidates for the reranker to filter down
        retrieval_k = 25

        dense_results = self.vector_store.query(query, top_k=retrieval_k)
        bm25_results = self.bm25_index.query(query, top_k=retrieval_k)

        logger.debug(
            f"Retrieved {len(dense_results)} dense and {len(bm25_results)} BM25 results",
            event_type="retrieval_results",
            dense_count=len(dense_results),
            bm25_count=len(bm25_results)
        )

        rrf_top_k = 30 if use_reranker else self.top_k
        combined = self._reciprocal_rank_fusion(dense_results, bm25_results, top_k=rrf_top_k)

        logger.info(
            f"RRF returned {len(combined)} candidate chunks",
            event_type="rrf_complete",
            chunk_count=len(combined),
            query_preview=query[:50]
        )

        if use_reranker and len(combined) > 0:
            try:
                from app.rag.reranker import rerank_chunks
                reranked = rerank_chunks(query, combined, top_k=self.top_k)

                logger.info(
                    f"Reranking reduced {len(combined)} to {len(reranked)} chunks",
                    event_type="retrieval_complete",
                    pre_rerank_count=len(combined),
                    post_rerank_count=len(reranked)
                )

                return reranked

            except ImportError:
                logger.debug(
                    "Reranker not available, using RRF ranking",
                    event_type="reranker_unavailable"
                )
            except Exception as e:
                logger.warning(
                    f"Reranking failed, using RRF ranking: {str(e)}",
                    event_type="rerank_error",
                    error=str(e)
                )

        return combined[:self.top_k]

    def _rebuild_bm25_from_chromadb(self) -> bool:
        """Fallback: rebuild BM25 from ChromaDB if pickle is missing/corrupt."""
        try:
            count = self.vector_store.count()
            if count == 0:
                return False

            # batch to avoid OOM on large collections
            BATCH_SIZE = 1000
            all_documents = []
            all_metadatas = []
            offset = 0

            while offset < count:
                results = self.vector_store.collection.get(
                    include=["documents", "metadatas"],
                    limit=BATCH_SIZE,
                    offset=offset
                )

                if not results["documents"]:
                    break

                all_documents.extend(results["documents"])
                all_metadatas.extend(results["metadatas"])
                offset += len(results["documents"])

                logger.debug(
                    f"Loaded batch for BM25 rebuild",
                    event_type="bm25_rebuild_batch",
                    batch_size=len(results["documents"]),
                    total_loaded=len(all_documents)
                )

            if not all_documents:
                return False

            self.bm25_index.documents = all_documents
            self.bm25_index.metadatas = all_metadatas

            tokenized_docs = [doc.lower().split() for doc in all_documents]
            self.bm25_index.bm25 = BM25Okapi(tokenized_docs)

            logger.info(
                f"Rebuilt BM25 index from ChromaDB with {count} documents",
                event_type="bm25_rebuilt",
                document_count=count
            )

            return True

        except Exception as e:
            logger.error(
                f"Failed to rebuild BM25 index: {str(e)}",
                event_type="bm25_rebuild_error",
                error=str(e)
            )
            return False

    def is_ready(self) -> bool:
        """Check stores are initialized. Rebuilds BM25 if needed."""
        if not self.vector_store.is_healthy():
            return False

        if self.vector_store.count() == 0:
            return False

        if not self.bm25_index.is_built():
            self._rebuild_bm25_from_chromadb()

        return self.bm25_index.is_built()

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the retriever."""
        return {
            "vector_store_count": self.vector_store.count(),
            "bm25_built": self.bm25_index.is_built(),
            "top_k": self.top_k
        }


# Global retriever instance
_retriever: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """Get the singleton retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
