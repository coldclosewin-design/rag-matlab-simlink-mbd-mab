from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

WORKSPACE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKSPACE_DIR.parent
INPUT_DIR = WORKSPACE_DIR / "input"
DB_DIR = WORKSPACE_DIR / "chroma_db_mbd"
COLLECTION_NAME = "mbd_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
BATCH_SIZE = 64
COVER_PAGE_MAX_CHARS = 100

DOCUMENT_INFO: dict[str, tuple[str, str]] = {
    "simulink_cg_guidelines.pdf": ("guideline", "CG"),
    "simulink_hi_guidelines.pdf": ("guideline", "HI"),
    "simulink_mab_guidelines.pdf": ("guideline", "MAB"),
    "simulink_ug.pdf": ("user_guide", "Simulink"),
    "variants.pdf": ("reference", "Simulink Variants"),
}


@dataclass
class PdfStats:
    pages: int = 0
    empty_pages: int = 0
    skipped_cover_pages: int = 0
    chunks: int = 0


def iter_pdf_chunks(
    pdf_path: Path,
    splitter: RecursiveCharacterTextSplitter,
    stats: PdfStats,
) -> Iterator[tuple[Document, str]]:
    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF is not supported: {pdf_path.name}")

    pdf_title = reader.metadata.title if reader.metadata else None
    title = str(pdf_title).strip() if pdf_title else pdf_path.stem
    document_type, domain = DOCUMENT_INFO.get(
        pdf_path.name, ("reference", "MBD")
    )
    source_path = pdf_path.relative_to(WORKSPACE_DIR).as_posix()

    for page_number, page in enumerate(reader.pages, start=1):
        stats.pages += 1
        text = (page.extract_text() or "").strip()
        if not text:
            stats.empty_pages += 1
            continue
        if page_number == 1 and len(text) <= COVER_PAGE_MAX_CHARS:
            stats.skipped_cover_pages += 1
            continue

        page_document = Document(
            page_content=text,
            metadata={
                "source_file": pdf_path.name,
                "source_path": source_path,
                "document_title": title,
                "document_type": document_type,
                "domain": domain,
                "page_number": page_number,
            },
        )
        for chunk_index, chunk in enumerate(splitter.split_documents([page_document])):
            chunk.metadata["chunk_index"] = chunk_index
            chunk_id = hashlib.sha256(
                f"{source_path}\0{page_number}\0{chunk_index}\0{chunk.page_content}".encode(
                    "utf-8"
                )
            ).hexdigest()
            stats.chunks += 1
            yield chunk, chunk_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a local Chroma index from the MBD PDF documents."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count extractable pages and chunks without calling the embedding API.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing MBD Chroma directory before indexing.",
    )
    args = parser.parse_args()
    if args.dry_run and args.rebuild:
        parser.error("--dry-run and --rebuild cannot be used together")

    pdf_paths = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {INPUT_DIR}")

    load_dotenv(PROJECT_ROOT / ".env")
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Set it in the project .env file; do not paste it into source code."
        )

    vector_store: Chroma | None = None
    if not args.dry_run:
        if DB_DIR.exists():
            if not args.rebuild:
                raise FileExistsError(
                    f"{DB_DIR} already exists. Use --rebuild to replace this index."
                )
            shutil.rmtree(DB_DIR)

        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(DB_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    total_chunks = 0
    total_empty_pages = 0
    total_skipped_cover_pages = 0

    for pdf_path in pdf_paths:
        stats = PdfStats()
        batch_documents: list[Document] = []
        batch_ids: list[str] = []
        print(f"Processing {pdf_path.name}...")

        for chunk, chunk_id in iter_pdf_chunks(pdf_path, splitter, stats):
            if args.dry_run:
                continue

            batch_documents.append(chunk)
            batch_ids.append(chunk_id)
            if len(batch_documents) == BATCH_SIZE:
                assert vector_store is not None
                vector_store.add_documents(batch_documents, ids=batch_ids)
                total_chunks += len(batch_documents)
                print(f"  Indexed {total_chunks} chunks so far")
                batch_documents.clear()
                batch_ids.clear()

        if not args.dry_run and batch_documents:
            assert vector_store is not None
            vector_store.add_documents(batch_documents, ids=batch_ids)
            total_chunks += len(batch_documents)

        if args.dry_run:
            total_chunks += stats.chunks
        total_empty_pages += stats.empty_pages
        total_skipped_cover_pages += stats.skipped_cover_pages
        print(
            f"  Pages: {stats.pages}; chunks: {stats.chunks}; "
            f"pages without extractable text: {stats.empty_pages}; "
            f"short cover pages skipped: {stats.skipped_cover_pages}"
        )

    if args.dry_run:
        print(
            f"Dry run complete. PDFs: {len(pdf_paths)}; "
            f"chunks: {total_chunks}; "
            f"pages without extractable text: {total_empty_pages}; "
            f"short cover pages skipped: {total_skipped_cover_pages}"
        )
        return

    print(
        f"Index complete. Chunks: {total_chunks}; "
        f"pages without extractable text: {total_empty_pages}; "
        f"short cover pages skipped: {total_skipped_cover_pages}; "
        f"database: {DB_DIR}"
    )
if __name__ == "__main__":
    main()
