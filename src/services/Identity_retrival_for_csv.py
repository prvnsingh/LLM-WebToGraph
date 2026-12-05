from langchain_community.document_loaders import CSVLoader
from app import utils
from app.llm_prompter import LlmPrompter
from components.base_component import BaseComponent
from datalayer.Neo4jDumper import Neo4jDumper


class NameIdentityRetrievalForCsv(BaseComponent):
    def __init__(self, model_name, data_path):
        """
        The __init__ function is called when the class is instantiated.
        It sets up the instance of the class, and defines all its attributes.
        """
        super().__init__('NameIdentityRetrievalForCsv')
        self.sources = utils.read_yaml_file(data_path)
        self.csv_sources = self.sources.get('csv', [])
        self.neo4j_instance = Neo4jDumper(config_path='app/config.yml')
        self.llm_prompter = LlmPrompter(model=model_name)

    def run(self, **kwargs):
        """
        The run function is the main function of this module. It takes in a list of csv files and extracts knowledge graph from them using openai api.
        The knowledge graph is then dumped into neo4j database.
        """
        for csvfile in self.csv_sources:
            self.logger.info(f'Processing CSV: {csvfile}')
            loader = CSVLoader(file_path=csvfile)
            documents = loader.load()

            if not documents:
                self.logger.warning(f'No documents loaded from {csvfile}, skipping')
                continue

            # Use the last document as input for extraction
            document = documents[-1]
            self.logger.info(f'Extracting knowledge graph from {len(document.page_content)} chars')

            # Extract knowledge graph using LlmPrompter (returns KnowledgeGraph object)
            kg = self.llm_prompter.run(document=document)

            # Store in Neo4j using proper graph document insertion
            self.neo4j_instance.run2(data=kg, document=document)
            self.logger.info(f'Knowledge graph populated successfully for data source: {csvfile}')
