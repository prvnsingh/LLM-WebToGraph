from langchain_community.document_loaders import CSVLoader
from app import utils
from app.llm_prompter import LlmPrompter
from components.base_component import BaseComponent
from datalayer.Neo4jDumper import Neo4jDumper
from datalayer.datapreprocessor import DataPreprocessor


class NameIdentityRetrievalForCsv(BaseComponent):
    def __init__(self, model_name, data_path, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the CSV knowledge graph extraction pipeline.

        :param model_name: OpenAI model name (e.g., 'gpt-3.5-turbo')
        :param data_path: Path to datasources.yml
        :param chunk_size: Size of text chunks for LLM processing
        :param chunk_overlap: Overlap between chunks
        """
        super().__init__('NameIdentityRetrievalForCsv')
        self.sources = utils.read_yaml_file(data_path)
        self.csv_sources = self.sources.get('csv', [])
        self.neo4j_instance = Neo4jDumper(config_path='app/config.yml')
        self.llm_prompter = LlmPrompter(model=model_name)
        self.preprocessor = DataPreprocessor(
            datasource=data_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def run(self, **kwargs):
        """
        Process all CSV sources, extract knowledge graphs, and store in Neo4j.
        """
        for csvfile in self.csv_sources:
            self.logger.info(f'Processing CSV: {csvfile}')
            loader = CSVLoader(file_path=csvfile)
            documents = loader.load()

            if not documents:
                self.logger.warning(f'No documents loaded from {csvfile}, skipping')
                continue

            self.logger.info(f'Loaded {len(documents)} document(s) from {csvfile}')

            # Use the last document (contains most data)
            document = documents[-1]

            # Chunk the document for LLM processing
            chunks = self.preprocessor.chunk_document(document)

            for i, chunk in enumerate(chunks):
                self.logger.info(f'Extracting chunk {i+1}/{len(chunks)} from {csvfile} ({len(chunk.page_content)} chars)')
                try:
                    # Extract knowledge graph using LlmPrompter
                    kg = self.llm_prompter.run(document=chunk)

                    # Store in Neo4j using proper graph document insertion
                    self.neo4j_instance.run2(data=kg, document=chunk)
                    self.logger.info(f'Chunk {i+1}/{len(chunks)} stored successfully')
                except Exception as e:
                    self.logger.error(f'Failed to process chunk {i+1}: {str(e)}')
                    continue

            self.logger.info(f'Knowledge graph extraction completed for: {csvfile}')
