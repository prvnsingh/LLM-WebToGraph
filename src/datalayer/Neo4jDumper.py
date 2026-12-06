import os

from langchain.graphs import Neo4jGraph
from langchain.graphs.graph_document import GraphDocument

from app import utils
from components.base_component import BaseComponent
from datalayer.KnowledgeGraph import map_to_base_node, map_to_base_relationship


class Neo4jDumper(BaseComponent):
    def __init__(self, config_path):
        super().__init__('Neo4jDumper')
        config = utils.read_yaml_file(config_path)
        self.uri = config.get('neo4j').get('uri')
        self.username = config.get('neo4j').get('username')
        self.password = os.getenv('NEO4J_PASSWORD', '')
        if not self.password:
            self.logger.warning('NEO4J_PASSWORD environment variable is not set')
        self.graph = Neo4jGraph(
            url=self.uri, username=self.username, password=self.password
        )

    # Deprecated: use run2() for proper graph document insertion
    def run(self, data):
        self.logger.warning("run() is deprecated, use run2() instead")
        # Placeholder for legacy key-value dump (kept for backward compatibility)
        self.logger.info("Deprecated run() called — use run2() for proper graph insertion")

    # New implementation using graph document
    def run2(self, data, document):
        self.start_timer()
        try:
            # Construct a graph document
            graph_document = GraphDocument(
                nodes=[map_to_base_node(node) for node in data.nodes],
                relationships=[map_to_base_relationship(rel) for rel in data.rels],
                source=document
            )

            # Store information into a graph
            self.graph.add_graph_documents([graph_document])
            elapsed = self.stop_timer()

            node_count = len(data.nodes)
            rel_count = len(data.rels)
            source_preview = str(document)[:100] if document else "N/A"
            self.info(f"Stored {node_count} nodes, {rel_count} relationships in {elapsed:.2f}s (source: {source_preview}...)")

        except Exception as e:
            elapsed = self.stop_timer()
            self.error(f"Failed to store graph document after {elapsed:.2f}s: {str(e)}")
            raise  # Re-raise so caller can handle
