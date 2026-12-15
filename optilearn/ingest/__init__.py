"""PDF ingestion: parse, chunk, embed and upsert."""

from .pipeline import IngestResult, ingest_pdf

__all__ = ["IngestResult", "ingest_pdf"]
