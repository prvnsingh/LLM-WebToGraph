import asyncio
from typing import Union, List

from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_community.document_transformers import BeautifulSoupTransformer
from app import utils
from app.llm_prompter import LlmPrompter
from components.base_component import BaseComponent
from datalayer.Neo4jDumper import Neo4jDumper
from datalayer.datapreprocessor import DataPreprocessor


class NameIdentityRetrievalForHtml(BaseComponent):
    def __init__(self, model_name, data_path, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the HTML knowledge graph extraction pipeline.

        :param model_name: OpenAI model name (e.g., 'gpt-3.5-turbo')
        :param data_path: Path to datasources.yml
        :param chunk_size: Size of text chunks for LLM processing
        :param chunk_overlap: Overlap between chunks
        """
        super().__init__('NameIdentityRetrievalForHtml')
        self.sources = utils.read_yaml_file(data_path)
        self.html_sources = self.sources.get('link', [])
        self.neo4j_instance = Neo4jDumper(config_path='app/config.yml')
        self.llm_prompter = LlmPrompter(model=model_name)
        self.preprocessor = DataPreprocessor(
            datasource=data_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    async def _process_single_url(self, link: str):
        """Process a single URL asynchronously."""
        self.logger.info(f'Processing HTML: {link}')
        try:
            loader = AsyncHtmlLoader(link)
            html_docs = await loader.aload()

            if not html_docs:
                self.logger.warning(f'No documents loaded from {link}, skipping')
                return

            bs_transformer = BeautifulSoupTransformer()
            docs_transformed = await bs_transformer.atransform_documents(
                html_docs, tags_to_extract=["table"]
            )

            if not docs_transformed:
                self.logger.warning(f'No tables extracted from {link}, skipping')
                return

            document = docs_transformed[0]
            content_preview = document.page_content[:500]
            self.logger.info(f'Extracted content preview: {content_preview}...')

            # Chunk the document for LLM processing
            chunks = self.preprocessor.chunk_document(document)

            for i, chunk in enumerate(chunks):
                self.logger.info(f'Extracting chunk {i+1}/{len(chunks)} from {link} ({len(chunk.page_content)} chars)')
                try:
                    # Extract knowledge graph using LlmPrompter
                    kg = self.llm_prompter.run(document=chunk)

                    # Store in Neo4j using proper graph document insertion
                    self.neo4j_instance.run2(data=kg, document=chunk)
                    self.logger.info(f'Chunk {i+1}/{len(chunks)} stored successfully')
                except Exception as e:
                    self.logger.error(f'Failed to process chunk {i+1}: {str(e)}')
                    continue

            self.logger.info(f'Knowledge graph extraction completed for: {link}')

        except Exception as e:
            self.logger.error(f'Error processing {link}: {str(e)}')

    async def run_async(self, **kwargs):
        """
        Process all HTML sources asynchronously.
        """
        tasks = [self._process_single_url(link) for link in self.html_sources]
        await asyncio.gather(*tasks, return_exceptions=True)
        self.logger.info('All HTML sources processed')

    def run(self, input: Union[str, List[float]]) -> str:
        pass
