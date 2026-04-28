"""
Document ingestion pipeline.

WHY custom ingestion over langchain's default pipelines:
1. Full control over chunking strategy
2. Custom metadata extraction (document title, section headings)
3. Contextual chunk prefixing for better retrieval
4. Clear separation of concerns for testing

Chunking Strategy:
- Recursive character splitting with semantic awareness
- CHUNK_SIZE tokens (~512) provides enough context for meaningful retrieval
- CHUNK_OVERLAP (~50 tokens, ~10%) preserves context across boundaries
- Each chunk prefixed with document title and section for context
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import hashlib

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.utils.logger import logger


@dataclass
class DocumentChunk:
    """
    Represents a single chunk of a document with metadata.

    Attributes:
        text: The chunk text (with contextual prefix)
        raw_text: The original chunk text without prefix
        metadata: Dictionary containing source info
    """
    text: str
    raw_text: str
    metadata: Dict[str, Any]

    @property
    def source_file(self) -> str:
        return self.metadata.get("source_file", "unknown")

    @property
    def chunk_index(self) -> int:
        return self.metadata.get("chunk_index", 0)

    @property
    def section_heading(self) -> Optional[str]:
        return self.metadata.get("section_heading")


class DocumentIngestionService:
    """
    Service for ingesting documents from the knowledge base directory.

    Handles:
    - Loading PDF, TXT, and Markdown files
    - Extracting section headings for context
    - Chunking with configurable size and overlap
    - Prefixing chunks with document/section context
    """

    def __init__(self):
        settings = get_settings()
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP

        # WHY RecursiveCharacterTextSplitter:
        # Tries to split on natural boundaries (paragraphs, sentences)
        # before falling back to character-level splits.
        # This preserves semantic coherence better than naive splitting.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,  # Using character count as proxy for tokens
            separators=["\n\n", "\n", ". ", " ", ""]  # Priority order
        )

    def _get_file_loader(self, file_path: Path):
        """
        Get the appropriate loader based on file extension.

        Returns None for unsupported file types.
        """
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return PyPDFLoader(str(file_path))
        elif suffix == ".txt":
            return TextLoader(str(file_path), encoding="utf-8")
        elif suffix in [".md", ".markdown"]:
            # Using basic text loader for markdown to avoid unstructured dependency issues
            return TextLoader(str(file_path), encoding="utf-8")
        else:
            return None

    def _extract_section_heading(self, text: str) -> Optional[str]:
        """
        Extract the most relevant section heading from chunk text.

        WHY extract section headings:
        Provides additional context for retrieval and helps users
        understand where the information came from.

        Looks for common heading patterns:
        - Markdown: # Heading, ## Heading, ### Heading
        - Numbered: 1. Heading, 1.1 Heading
        - All caps: SECTION HEADING
        """
        # Try markdown headings first
        md_heading = re.search(r'^#{1,3}\s+(.+)$', text, re.MULTILINE)
        if md_heading:
            return md_heading.group(1).strip()

        # Try numbered headings
        numbered = re.search(r'^\d+\.?\d*\.?\s+([A-Z][^\n]+)$', text, re.MULTILINE)
        if numbered:
            return numbered.group(1).strip()

        # Try all-caps headings (at least 3 words)
        caps = re.search(r'^([A-Z][A-Z\s]{10,})$', text, re.MULTILINE)
        if caps:
            return caps.group(1).strip().title()

        return None

    def _create_contextual_prefix(
        self,
        filename: str,
        section_heading: Optional[str]
    ) -> str:
        """
        Create the contextual prefix for a chunk.

        Format: "[Doc: {filename} | Section: {heading}] "

        WHY contextual prefix:
        1. Embedding model captures document context
        2. Retrieval can match on document/section names
        3. LLM sees source attribution in context
        """
        doc_name = Path(filename).stem  # Remove extension
        doc_name = doc_name.replace("_", " ").replace("-", " ")

        if section_heading:
            return f"[Doc: {doc_name} | Section: {section_heading}] "
        else:
            return f"[Doc: {doc_name}] "

    def _generate_chunk_id(self, source_file: str, chunk_index: int, text: str) -> str:
        """Generate a unique ID for a chunk based on content hash."""
        content = f"{source_file}:{chunk_index}:{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()

    def load_and_chunk_file(self, file_path: Path) -> List[DocumentChunk]:
        """
        Load a single file and split into chunks.

        Args:
            file_path: Path to the file to load

        Returns:
            List of DocumentChunk objects
        """
        loader = self._get_file_loader(file_path)
        if loader is None:
            logger.warning(
                f"Unsupported file type: {file_path.suffix}",
                event_type="ingestion_skip",
                file_path=str(file_path)
            )
            return []

        try:
            # Load document
            documents = loader.load()

            if not documents:
                logger.warning(
                    f"No content loaded from file: {file_path}",
                    event_type="ingestion_empty",
                    file_path=str(file_path)
                )
                return []

            # Combine all pages/sections into one text for splitting
            full_text = "\n\n".join(doc.page_content for doc in documents)

            # Split into chunks
            text_chunks = self.text_splitter.split_text(full_text)

            # Create DocumentChunk objects with metadata
            chunks = []
            filename = file_path.name
            current_section = None

            for i, chunk_text in enumerate(text_chunks):
                # Try to extract section heading from this chunk
                section = self._extract_section_heading(chunk_text)
                if section:
                    current_section = section

                # Create contextual prefix
                prefix = self._create_contextual_prefix(filename, current_section)

                # Create chunk with prefix
                prefixed_text = prefix + chunk_text

                chunk = DocumentChunk(
                    text=prefixed_text,
                    raw_text=chunk_text,
                    metadata={
                        "source_file": filename,
                        "chunk_index": i,
                        "section_heading": current_section,
                        "chunk_id": self._generate_chunk_id(filename, i, chunk_text),
                        "file_path": str(file_path),
                        "char_count": len(chunk_text),
                    }
                )
                chunks.append(chunk)

            logger.info(
                f"Loaded and chunked file: {filename}",
                event_type="file_ingested",
                file_path=str(file_path),
                chunk_count=len(chunks)
            )

            return chunks

        except Exception as e:
            logger.error(
                f"Error loading file: {file_path}",
                event_type="ingestion_error",
                file_path=str(file_path),
                error=str(e)
            )
            return []

    def load_directory(self, directory: Path) -> List[DocumentChunk]:
        """
        Load all supported files from a directory.

        Args:
            directory: Path to the directory containing documents

        Returns:
            List of all DocumentChunk objects from all files
        """
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        all_chunks = []
        supported_extensions = {".pdf", ".txt", ".md", ".markdown"}

        # Get all supported files
        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in supported_extensions
        ]

        if not files:
            logger.warning(
                f"No supported files found in directory",
                event_type="ingestion_no_files",
                directory=str(directory)
            )
            return []

        logger.info(
            f"Starting ingestion of {len(files)} files",
            event_type="ingestion_start",
            directory=str(directory),
            file_count=len(files)
        )

        for file_path in files:
            chunks = self.load_and_chunk_file(file_path)
            all_chunks.extend(chunks)

        logger.info(
            f"Ingestion complete",
            event_type="ingestion_complete",
            total_chunks=len(all_chunks),
            file_count=len(files)
        )

        return all_chunks


def get_ingestion_service() -> DocumentIngestionService:
    """Get an instance of the document ingestion service."""
    return DocumentIngestionService()
