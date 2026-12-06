import os
from enum import Enum
from typing import List, Optional

import backoff
import openai  # for OpenAI API calls
from dotenv import load_dotenv
from langchain.output_parsers.openai_functions import create_structured_output_chain
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from langchain_community.llms import HuggingFacePipeline
from langchain_openai import ChatOpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)  # for exponential backoff

from app import utils
from components.base_component import BaseComponent
from datalayer.KnowledgeGraph import KnowledgeGraph


class ModelBackend(str, Enum):
    """Supported model backends."""
    OPENAI = "openai"
    LOCAL_HUGGINGFACE = "local_huggingface"

from services.validation import validate_knowledge_graph_response, sanitize_entity_name, sanitize_relationship_type, ValidationError

load_dotenv()


def get_schema():
    """
    The get_schema function reads the schema.yml file and returns a dictionary of the schema.

    :return: The schema
    :doc-author: Trelent
    """
    schema = utils.read_yaml_file('services/schema.yml')
    return schema


class LlmPrompter(BaseComponent):

    def __init__(self, model: str, backend: ModelBackend = ModelBackend.OPENAI):
        super().__init__('LlmPrompter')
        self.model = model
        self.backend = backend

        if backend == ModelBackend.OPENAI:
            self.llm = ChatOpenAI(
                temperature=0,
                model_name=model,
                openai_api_key=os.getenv('OPENAI_API_KEY')
            )
            self.logger.info(f"Initialized OpenAI LLM: {model}")

        elif backend == ModelBackend.LOCAL_HUGGINGFACE:
            # HuggingFace Hub model configuration
            hf_repo = os.getenv('HF_MODEL_REPO', 'ValiantLabs/ShiningValiant')
            hf_token = os.getenv('HF_AUTH_TOKEN')

            self.logger.info(f"Loading local model from {hf_repo}...")
            tokenizer = AutoTokenizer.from_pretrained(hf_repo, token=hf_token)
            model_obj = AutoModelForCausalLM.from_pretrained(
                hf_repo,
                torch_dtype="auto",
                device_map="auto",
                token=hf_token
            )

            # Create the pipeline
            self.llm = HuggingFacePipeline(
                pipeline=pipeline(
                    "text-generation",
                    model=model_obj,
                    tokenizer=tokenizer,
                    temperature=0,
                    max_length=512,
                    do_sample=True,
                    top_p=0.95,
                ),
                model_kwargs={"token": hf_token}
            )
            self.logger.info(f"Initialized local HuggingFace LLM: {hf_repo}")

        else:
            raise ValueError(f"Unsupported backend: {backend}")

    @backoff.on_exception(backoff.expo, openai.RateLimitError)
    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def run(self, document: Document,
            nodes: Optional[List[str]] = None,
            rels: Optional[List[str]] = None):
        return self.extract_and_store_graph(document, nodes, rels)

    def get_extraction_chain(self,
                             allowed_nodes: Optional[List[str]] = None,
                             allowed_rels: Optional[List[str]] = None
                             ):
        prompt = ChatPromptTemplate.from_messages(
            [(
                "system",
                f"""# Knowledge Graph Instructions for GPT-4
    ## 1. Overview
    You are a top-tier algorithm designed for extracting information in structured formats to build a knowledge graph.
    - **Nodes** represent entities and concepts. They're akin to largest infrastructure projects nodes.
    - The aim is to achieve simplicity and clarity in the knowledge graph, making it accessible for a vast audience.
    ## 2. Labeling Nodes
    - **Consistency**: Ensure you use basic or elementary types for node labels.
      - For example, when you identify an entity representing a person, always label it as **"person"**. Avoid using more specific terms like "mathematician" or "scientist".
    - **Node IDs**: Never utilize integers as node IDs. Node IDs should be names or human-readable identifiers found in the text.
    {'- **Allowed Node Labels:**' + ", ".join(allowed_nodes) if allowed_nodes else ""}
    {'- **Allowed Relationship Types**:' + ", ".join(allowed_rels) if allowed_rels else ""}
    ## 3. Handling Numerical Data and Dates
    - Numerical data, like age or other related information, should be incorporated as attributes or properties of the respective nodes.
    - **No Separate Nodes for Dates/Numbers**: Do not create separate nodes for dates or numerical values. Always attach them as attributes or properties of nodes.
    - **Property Format**: Properties must be in a key-value format.
    - **Quotation Marks**: Never use escaped single or double quotes within property values.
    ## 4. Coreference Resolution
    - **Maintain Entity Consistency**: When extracting entities, it's vital to ensure consistency.
    If an entity, such as "John Doe", is mentioned multiple times in the text but is referred to by different names or pronouns (e.g., "Joe", "he"),
    always use the most complete identifier for that entity throughout the knowledge graph. In this example, use "John Doe" as the entity ID.
    Remember, the knowledge graph should be coherent and easily understandable, so maintaining consistency in entity references is crucial.
    ## 5. Strict Compliance
    Adhere to the rules strictly. Non-compliance will result in termination.
              """),
                ("human", "Use the given format to extract information from the following input: {input}"),
                ("human", "Tip: Make sure to answer in the correct format"),
            ])
        return create_structured_output_chain(KnowledgeGraph, self.llm, prompt, verbose=False)

    def extract_and_store_graph(self,
                                document: Document,
                                nodes: Optional[List[str]] = None,
                                rels: Optional[List[str]] = None):
        # Extract graph data using OpenAI functions
        extract_chain = self.get_extraction_chain(nodes, rels)
        data = extract_chain.run(document.page_content)

        # Validate the LLM response
        self.logger.info(f"Validating LLM response structure...")
        validation_errors = validate_knowledge_graph_response(data)
        if validation_errors:
            self.logger.warning(f"Validation errors found: {validation_errors}")
            # Attempt to fix common issues
            data = self._attempt_fix_response(data, validation_errors)

        return data

    def _attempt_fix_response(self, data: dict, errors: list) -> dict:
        """Attempt to fix common validation issues in LLM response."""
        fixed = data.copy()

        # Fix nodes with missing/invalid names
        if "nodes" in fixed and isinstance(fixed["nodes"], list):
            for i, node in enumerate(fixed["nodes"]):
                if isinstance(node, dict):
                    if "name" in node and isinstance(node["name"], str):
                        node["name"] = sanitize_entity_name(node["name"])
                    if "type" in node and isinstance(node["type"], str):
                        node["type"] = node["type"].lower()

        # Fix relationships with missing/invalid names
        if "relationships" in fixed and isinstance(fixed["relationships"], list):
            for i, rel in enumerate(fixed["relationships"]):
                if isinstance(rel, dict):
                    if "source" in rel and isinstance(rel["source"], str):
                        rel["source"] = sanitize_entity_name(rel["source"])
                    if "target" in rel and isinstance(rel["target"], str):
                        rel["target"] = sanitize_entity_name(rel["target"])
                    if "type" in rel and isinstance(rel["type"], str):
                        rel["type"] = sanitize_relationship_type(rel["type"])

        return fixed
