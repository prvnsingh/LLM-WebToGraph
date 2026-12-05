from typing import Union, List

from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_community.document_transformers import BeautifulSoupTransformer
from app import utils
from app.llm_prompter import LlmPrompter
from components.base_component import BaseComponent
from datalayer.Neo4jDumper import Neo4jDumper


class NameIdentityRetrievalForHtml(BaseComponent):
    def __init__(self, model_name, data_path):
        """
        The __init__ function is called when the class is instantiated.
        It sets up the initial values of all attributes for an instance of a class.
        """
        super().__init__('NameIdentityRetrievalForHtml')
        self.sources = utils.read_yaml_file(data_path)
        self.html_sources = self.sources.get('link', [])
        self.neo4j_instance = Neo4jDumper(config_path='app/config.yml')
        self.llm_prompter = LlmPrompter(model=model_name)

    def run_async(self, **kwargs):
        """
        The run_async function is used to run the pipeline asynchronously.
            It takes in a list of html sources and extracts knowledge graph from them using openai api.
            The extracted knowledge graph is then dumped into neo4j database.
        """
        for link in self.html_sources:
            self.logger.info(f'Processing HTML: {link}')
            loader = AsyncHtmlLoader(link)
            html = loader.load()

            bs_transformer = BeautifulSoupTransformer()
            docs_transformed = bs_transformer.transform_documents(html, tags_to_extract=["table"])

            if not docs_transformed:
                self.logger.warning(f'No documents extracted from {link}, skipping')
                continue

            document = docs_transformed[0]
            content_preview = document.page_content[:500]
            self.logger.info(f'Extracted content preview: {content_preview}...')

            # Extract knowledge graph using LlmPrompter (returns KnowledgeGraph object)
            kg = self.llm_prompter.run(document=document)

            # Store in Neo4j using proper graph document insertion
            self.neo4j_instance.run2(data=kg, document=document)
            self.logger.info(f'Knowledge graph populated successfully for data source: {link}')

    def run(self, input: Union[str, List[float]]) -> str:
        pass
