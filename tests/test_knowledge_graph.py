"""Tests for KnowledgeGraph model."""
import pytest
from datalayer.KnowledgeGraph import (
    KnowledgeGraph, Node, Relationship, Property,
    map_to_base_node, map_to_base_relationship,
    props_to_dict
)


class TestProperty:
    """Tests for Property model."""

    def test_valid_property(self):
        prop = Property(key="name", value="John Doe")
        assert prop.key == "name"
        assert prop.value == "John Doe"

    def test_empty_key_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            Property(key="", value="test")

    def test_empty_value_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            Property(key="test", value="")

    def test_whitespace_key_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            Property(key="   ", value="test")


class TestNode:
    """Tests for Node model."""

    def test_valid_node(self):
        node = Node(id="john_doe", type="person")
        assert node.id == "john_doe"
        assert node.type == "person"

    def test_node_with_properties(self):
        node = Node(
            id="john_doe",
            type="person",
            properties=[Property(key="age", value="30")]
        )
        assert len(node.properties) == 1
        assert node.properties[0].key == "age"

    def test_empty_id_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            Node(id="", type="person")

    def test_empty_type_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            Node(id="test", type="")


class TestRelationship:
    """Tests for Relationship model."""

    def test_valid_relationship(self):
        source = Node(id="john", type="person")
        target = Node(id="jane", type="person")
        rel = Relationship(source=source, target=target, type="knows")
        assert rel.type == "knows"

    def test_relationship_with_properties(self):
        source = Node(id="john", type="person")
        target = Node(id="jane", type="person")
        rel = Relationship(
            source=source,
            target=target,
            type="works_with",
            properties=[Property(key="since", value="2020")]
        )
        assert len(rel.properties) == 1

    def test_empty_type_raises(self):
        source = Node(id="john", type="person")
        target = Node(id="jane", type="person")
        with pytest.raises(Exception):  # Pydantic validation error
            Relationship(source=source, target=target, type="")


class TestKnowledgeGraph:
    """Tests for KnowledgeGraph model."""

    def test_valid_knowledge_graph(self):
        kg = KnowledgeGraph(
            nodes=[Node(id="john", type="person")],
            rels=[Relationship(
                source=Node(id="john", type="person"),
                target=Node(id="jane", type="person"),
                type="knows"
            )]
        )
        assert len(kg.nodes) == 1
        assert len(kg.rels) == 1

    def test_empty_nodes_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            KnowledgeGraph(nodes=[], rels=[])

    def test_empty_rels_raises(self):
        with pytest.raises(Exception):  # Pydantic validation error
            KnowledgeGraph(nodes=[], rels=[])


class TestMapFunctions:
    """Tests for mapping functions."""

    def test_map_to_base_node(self):
        node = Node(id="john_doe", type="person")
        base_node = map_to_base_node(node)
        assert base_node.id == "John_Doe"
        assert base_node.type == "Person"
        assert "name" in base_node.properties

    def test_map_to_base_relationship(self):
        source = Node(id="john", type="person")
        target = Node(id="jane", type="person")
        rel = Relationship(source=source, target=target, type="knows")
        base_rel = map_to_base_relationship(rel)
        assert base_rel.source.id == "John"
        assert base_rel.target.id == "Jane"
        assert base_rel.type == "knows"

    def test_props_to_dict(self):
        props = [Property(key="name", value="John"), Property(key="age", value="30")]
        result = props_to_dict(props)
        assert result == {"name": "John", "age": "30"}

    def test_props_to_dict_empty(self):
        assert props_to_dict(None) == {}
