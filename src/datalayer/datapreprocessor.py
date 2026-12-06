from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain.schema import Document
from app import utils
from components.base_component import BaseComponent

pre_defined_sources = ('link', 'csv')


class DataPreprocessor(BaseComponent):
    def __init__(self, datasource, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the DataPreprocessor with configurable chunking parameters.

        :param datasource: Path to the datasources.yml file
        :param chunk_size: Maximum size of each chunk in characters
        :param chunk_overlap: Number of characters to overlap between chunks
        """
        super().__init__('DataPreprocessor')
        self.sources = utils.read_yaml_file(datasource)
        self.csv_sources = self.sources.get('csv', [])
        self.html_sources = self.sources.get('link', [])
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def get_csv_sources(self):
        return self.csv_sources

    def get_html_sources(self):
        return self.html_sources

    def chunk_document(self, document: Document) -> list:
        """
        Split a document into smaller chunks for LLM processing.

        :param document: Input document to split
        :return: List of smaller Document objects
        """
        try:
            chunks = self.text_splitter.split_text(document.page_content)
            chunk_docs = [
                Document(page_content=chunk, metadata=document.metadata)
                for chunk in chunks
            ]
            self.logger.info(f'Split document into {len(chunk_docs)} chunks (size: {self.chunk_size}, overlap: {self.chunk_overlap})')
            return chunk_docs
        except Exception as e:
            self.logger.error(f'Error chunking document: {str(e)}')
            # Fallback: return the original document as a single chunk
            return [document]

    def chunk_documents(self, documents: list) -> list:
        """
        Chunk a list of documents.

        :param documents: List of Document objects
        :return: Flattened list of chunked Document objects
        """
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    def run(self, **kwargs):
        """
        Process and chunk documents from all sources.

        :return: List of chunked documents
        """
        raise NotImplementedError("Use chunk_document() or chunk_documents() methods instead")
