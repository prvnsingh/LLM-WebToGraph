"""Tests for validation module."""
import pytest
from services.validation import (
    validate_schema,
    validate_knowledge_graph_response,
    sanitize_entity_name,
    sanitize_relationship_type,
    ValidationError,
)


class TestValidateSchema:
    """Tests for schema validation."""

    def test_valid_schema(self):
        schema = {
            "properties": [
                {"name": "entity_name", "type": "str"},
                {"name": "entity_type", "type": "str"},
            ]
        }
        assert validate_schema(schema) == []

    def test_invalid_schema_not_dict(self):
        assert validate_schema("not a dict") == ["Schema must be a dictionary"]

    def test_missing_properties(self):
        schema = {"type": "object"}
        errors = validate_schema(schema)
        assert "Schema missing 'properties' key" in errors

    def test_empty_properties_list(self):
        schema = {"properties": []}
        errors = validate_schema(schema)
        assert "'properties' list is empty" in errors

    def test_property_missing_name(self):
        schema = {"properties": [{"type": "str"}]}
        errors = validate_schema(schema)
        assert "Property at index 0 missing 'name'" in errors

    def test_property_missing_type(self):
        schema = {"properties": [{"name": "test"}]}
        errors = validate_schema(schema)
        assert "Property at index 0 missing 'type'" in errors

    def test_property_empty_name(self):
        schema = {"properties": [{"name": "", "type": "str"}]}
        errors = validate_schema(schema)
        assert "Property at index 0: 'name' must be a non-empty string" in errors


class TestValidateKnowledgeGraphResponse:
    """Tests for knowledge graph response validation."""

    def test_valid_response(self):
        response = {
            "nodes": [
                {"name": "John Doe", "type": "person", "description": "A person"}
            ],
            "relationships": [
                {"source": "John Doe", "target": "Jane Doe", "type": "knows"}
            ]
        }
        assert validate_knowledge_graph_response(response) == []

    def test_missing_nodes(self):
        response = {"relationships": []}
        errors = validate_knowledge_graph_response(response)
        assert "Missing 'nodes' key" in errors

    def test_missing_relationships(self):
        response = {"nodes": []}
        errors = validate_knowledge_graph_response(response)
        assert "Missing 'relationships' key" in errors

    def test_invalid_node_name(self):
        response = {
            "nodes": [{"name": "", "type": "person"}],
            "relationships": []
        }
        errors = validate_knowledge_graph_response(response)
        assert any("name" in e and "non-empty" in e for e in errors)

    def test_invalid_relationship_type(self):
        response = {
            "nodes": [],
            "relationships": [{"source": "A", "target": "B", "type": ""}]
        }
        errors = validate_knowledge_graph_response(response)
        assert any("type" in e and "non-empty" in e for e in errors)


class TestSanitizeFunctions:
    """Tests for entity name and relationship type sanitization."""

    def test_sanitize_entity_name(self):
        assert sanitize_entity_name("John Doe") == "John_Doe"
        assert sanitize_entity_name("hello world!") == "helloworld"
        assert sanitize_entity_name("123") == "entity_123"
        assert sanitize_entity_name("test_name") == "testname"

    def test_sanitize_relationship_type(self):
        assert sanitize_relationship_type("knows") == "KNOWS"
        assert sanitize_relationship_type("works for") == "WORKS_FOR"
        assert sanitize_relationship_type("123") == "REL_123"
        assert sanitize_relationship_type("hello!") == "HELLO"
