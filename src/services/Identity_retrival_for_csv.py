from langchain_community.document_loaders import CSVLoader
from app import utils
from app.llm_prompter import LlmPrompter
from components.base_component import BaseComponent
from datalayer.Neo4jDumper import Neo4jDumper
from datalayer.datapreprocessor import DataPreprocessor
from services.validation import validate_schema, validate_knowledge_graph_response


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
        self.set_request_id('csv')
        self.sources = utils.read_yaml_file(data_path)
        self.csv_sources = self.sources.get('csv', [])
        self.neo4j_instance = Neo4jDumper(config_path='app/config.yml')
        self.llm_prompter = LlmPrompter(model=model_name)
        self.preprocessor = DataPreprocessor(
            datasource=data_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # Validate schema on init
        from app.llm import get_schema
        schema_errors = validate_schema(get_schema())
        if schema_errors:
            self.logger.warning(f"Schema validation issues: {schema_errors}")

    def run(self, **kwargs):
        """
        Process all CSV sources, extract knowledge graphs, and store in Neo4j.
        """
        self.start_timer()
        total_chunks = 0
        successful_chunks = 0

        for csvfile in self.csv_sources:
            self.info(f'Processing CSV: {csvfile}')
            loader = CSVLoader(file_path=csvfile)
            documents = loader.load()

            if not documents:
                self.warning(f'No documents loaded from {csvfile}, skipping')
                continue

            self.info(f'Loaded {len(documents)} document(s) from {csvfile}')

            # Use the last document (contains most data)
            document = documents[-1]

            # Chunk the document for LLM processing
            chunks = self.preprocessor.chunk_document(document)
            total_chunks += len(chunks)

            for i, chunk in enumerate(chunks):
                chunk_timer = self.llm_prompter.start_timer()
                try:
                    # Extract knowledge graph using LlmPrompter
                    kg = self.llm_prompter.run(document=chunk)

                    # Validate the response
                    validation_errors = validate_knowledge_graph_response(kg)
                    if validation_errors:
                        self.warning(f"Chunk {i+1} validation: {validation_errors}")

                    # Store in Neo4j using proper graph document insertion
                    self.neo4j_instance.run2(data=kg, document=chunk)
                    elapsed = self.llm_prompter.stop_timer()
                    self.info(f"Chunk {i+1}/{len(chunks)} stored in {elapsed:.2f}s")
                    successful_chunks += 1

                except Exception as e:
                    elapsed = self.llm_prompter.stop_timer()
                    self.error(f"Failed to process chunk {i+1} after {elapsed:.2f}s: {str(e)}")
                    continue

        total_elapsed = self.stop_timer()
        self.info(f"Pipeline complete: {successful_chunks}/{total_chunks} chunks processed in {total_elapsed:.2f}s")
