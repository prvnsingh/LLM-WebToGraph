import os
from enum import Enum
from typing import Optional

import backoff
import openai  # for OpenAI API calls
from dotenv import load_dotenv
from langchain.chains import create_extraction_chain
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

load_dotenv()


class ModelBackend(str, Enum):
    """Supported model backends."""
    OPENAI = "openai"
    LOCAL_HUGGINGFACE = "local_huggingface"


def get_schema():
    """
    The get_schema function reads the schema.yml file and returns a dictionary of the schema.

    :return: The schema
    :doc-author: Trelent
    """
    schema = utils.read_yaml_file('services/schema.yml')
    return schema


class Llm(BaseComponent):

    def __init__(self, model: str, backend: ModelBackend = ModelBackend.OPENAI):
        super().__init__('Llm')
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
    def run(self, input_text):
        """
        The run function is the main entry point for your component.
        It will be called with a string of text to process, and should return a dictionary of results.
        The keys in this dictionary are the names of slots that you defined in your schema.

        :param self: Represent the instance of the class
        :param input_text: Pass the text that we want to extract entities from
        :return: A dictionary with the following structure:
        """
        schema = get_schema()
        self.logger.info(f'schema: {schema}')
        chain = create_extraction_chain(schema, self.llm)
        llm_response = chain.run(input_text)
        self.logger.info(f'llm_response: {llm_response}')
        return llm_response
