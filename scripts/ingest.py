#!/usr/bin/env python3
"""
CLI script for document ingestion.

Reads all supported files from data/knowledge_base/ and ingests them into
the vector store (ChromaDB) and builds the BM25 index.

Features:
- Loads PDF, TXT, and Markdown files
- Applies contextual chunking with document/section prefixes
- Generates embeddings using sentence-transformers
- Stores in ChromaDB with full metadata
- Builds BM25 index for hybrid retrieval
- Can be re-run safely (clears old collection first)

Usage:
    python scripts/ingest.py [--knowledge-base data/knowledge_base]

The script will:
1. Clear any existing data in the vector store
2. Load all documents from the knowledge base directory
3. Chunk documents with contextual prefixes
4. Generate embeddings in batches
5. Store chunks in ChromaDB
6. Build BM25 index
7. Print summary statistics
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import get_settings
from app.rag.retrieval import get_retriever
from app.utils.logger import logger


def print_banner():
    """Print a nice banner for the CLI."""
    print()
    print("=" * 60)
    print("  Document Ingestion Pipeline")
    print("  Domain-Specific AI Assistant")
    print("=" * 60)
    print()


def print_summary(
    file_count: int,
    chunk_count: int,
    elapsed_seconds: float,
    kb_path: Path
):
    """Print ingestion summary statistics."""
    print()
    print("-" * 40)
    print("INGESTION COMPLETE")
    print("-" * 40)
    print(f"Knowledge Base:  {kb_path}")
    print(f"Files Processed: {file_count}")
    print(f"Chunks Created:  {chunk_count}")
    print(f"Time Elapsed:    {elapsed_seconds:.2f} seconds")
    print(f"Chunks/Second:   {chunk_count / elapsed_seconds:.1f}" if elapsed_seconds > 0 else "N/A")
    print("-" * 40)
    print()


def list_files(kb_path: Path) -> list:
    """List all supported files in the knowledge base directory."""
    supported_extensions = {".pdf", ".txt", ".md", ".markdown"}
    files = [
        f for f in kb_path.iterdir()
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]
    return sorted(files, key=lambda x: x.name)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest documents into the knowledge base"
    )
    parser.add_argument(
        "--knowledge-base",
        default="data/knowledge_base",
        help="Path to the knowledge base directory (default: data/knowledge_base)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be ingested without actually ingesting"
    )

    args = parser.parse_args()

    # Resolve path relative to project root
    kb_path = project_root / args.knowledge_base

    print_banner()

    # Check if knowledge base directory exists
    if not kb_path.exists():
        print(f"Error: Knowledge base directory not found: {kb_path}")
        print(f"Please create the directory and add documents to it.")
        sys.exit(1)

    if not kb_path.is_dir():
        print(f"Error: Path is not a directory: {kb_path}")
        sys.exit(1)

    # List files
    files = list_files(kb_path)

    if not files:
        print(f"Warning: No supported files found in {kb_path}")
        print("Supported formats: .pdf, .txt, .md, .markdown")
        sys.exit(1)

    print(f"Found {len(files)} file(s) to ingest:")
    for f in files:
        size_kb = f.stat().st_size / 1024
        print(f"  - {f.name} ({size_kb:.1f} KB)")
    print()

    # Dry run - just list files
    if args.dry_run:
        print("Dry run complete. Use without --dry-run to actually ingest.")
        sys.exit(0)

    # Confirm ingestion
    print("This will CLEAR existing data and re-ingest all documents.")
    print("Press Enter to continue or Ctrl+C to cancel...")

    try:
        input()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(0)

    # Start ingestion
    print("Starting ingestion...")
    start_time = time.perf_counter()

    try:
        # Get retriever (this initializes ChromaDB and embedding model)
        print("  Initializing retriever...")
        retriever = get_retriever()

        # Ingest documents
        print("  Loading and chunking documents...")
        print("  Generating embeddings...")
        print("  Storing in vector database...")

        chunk_count = retriever.ingest_documents(kb_path)

        elapsed = time.perf_counter() - start_time

        # Verify
        stats = retriever.get_stats()
        print(f"  Vector store count: {stats['vector_store_count']}")
        print(f"  BM25 index built: {stats['bm25_built']}")

        # Print summary
        print_summary(
            file_count=len(files),
            chunk_count=chunk_count,
            elapsed_seconds=elapsed,
            kb_path=kb_path
        )

        # Success
        print("Ingestion successful! The knowledge base is ready for queries.")
        print()
        print("Next steps:")
        print("  1. Start the server: uvicorn app.main:app --reload")
        print("  2. Test with: curl -X POST http://localhost:8000/query \\")
        print('       -H "Content-Type: application/json" \\')
        print('       -d \'{"question": "What are the system requirements?"}\'')
        print()

    except Exception as e:
        print(f"\nError during ingestion: {e}")
        logger.error(
            f"Ingestion failed: {str(e)}",
            event_type="ingestion_error",
            error=str(e)
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
