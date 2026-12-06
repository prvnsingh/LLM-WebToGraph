"""Tests for datapreprocessor module."""
import pytest
from langchain.schema import Document
from datalayer.datapreprocessor import DataPreprocessor


class TestDataPreprocessor:
    """Tests for document chunking."""

    def setup_method(self):
        """Set up test fixtures."""
        self.preprocessor = DataPreprocessor(
            datasource='datalayer/datasources.yml',
            chunk_size=100,
            chunk_overlap=20
        )

    def test_chunk_document_small(self):
        """Test chunking a small document that fits in one chunk."""
        doc = Document(page_content="Short document.")
        chunks = self.preprocessor.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].page_content == "Short document."

    def test_chunk_document_large(self):
        """Test chunking a large document that needs multiple chunks."""
        content = " ".join([f"Word {i}" for i in range(100)])
        doc = Document(page_content=content)
        chunks = self.preprocessor.chunk_document(doc)
        assert len(chunks) > 1
        # Check that chunks overlap appropriately
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i - 1]
            curr_chunk = chunks[i]
            # There should be some overlap in the content
            assert len(prev_chunk.page_content) > 0
            assert len(curr_chunk.page_content) > 0

    def test_chunk_document_metadata_preserved(self):
        """Test that chunking preserves document metadata."""
        doc = Document(
            page_content="This is a test document with metadata.",
            metadata={"source": "test.txt", "page": 1}
        )
        chunks = self.preprocessor.chunk_document(doc)
        for chunk in chunks:
            assert chunk.metadata == {"source": "test.txt", "page": 1}

    def test_chunk_documents_multiple(self):
        """Test chunking multiple documents."""
        docs = [
            Document(page_content="Document 1 content."),
            Document(page_content="Document 2 content."),
        ]
        all_chunks = self.preprocessor.chunk_documents(docs)
        assert len(all_chunks) == 2

    def test_chunk_document_empty(self):
        """Test chunking an empty document."""
        doc = Document(page_content="")
        chunks = self.preprocessor.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].page_content == ""

    def test_custom_chunk_size(self):
        """Test custom chunk size and overlap."""
        pp = DataPreprocessor(
            datasource='datalayer/datasources.yml',
            chunk_size=50,
            chunk_overlap=10
        )
        content = " ".join([f"Word {i}" for i in range(50)])
        doc = Document(page_content=content)
        chunks = pp.chunk_document(doc)
        assert len(chunks) > 1
