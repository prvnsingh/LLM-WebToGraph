"""Validation utilities for schema and LLM responses."""
import re
from typing import Any, Dict, List, Optional, Union


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


def validate_schema(schema: Dict[str, Any]) -> List[str]:
    """
    Validate the structure of schema.yml.

    Expected format:
    {
        "properties": [
            {"name": "entity_name", "type": "str"},
            ...
        ],
        "type": "object"
    }

    Returns a list of validation errors (empty if valid).
    """
    errors = []

    if not isinstance(schema, dict):
        errors.append("Schema must be a dictionary")
        return errors

    # Check for properties
    if "properties" not in schema:
        errors.append("Schema missing 'properties' key")
        return errors

    properties = schema["properties"]
    if not isinstance(properties, list):
        errors.append("'properties' must be a list")
        return errors

    if len(properties) == 0:
        errors.append("'properties' list is empty")
        return errors

    # Validate each property
    for i, prop in enumerate(properties):
        if not isinstance(prop, dict):
            errors.append(f"Property at index {i} must be a dictionary")
            continue

        if "name" not in prop:
            errors.append(f"Property at index {i} missing 'name'")
        elif not isinstance(prop["name"], str) or not prop["name"].strip():
            errors.append(f"Property at index {i}: 'name' must be a non-empty string")

        if "type" not in prop:
            errors.append(f"Property at index {i} missing 'type'")
        elif not isinstance(prop["type"], str) or not prop["type"].strip():
            errors.append(f"Property at index {i}: 'type' must be a non-empty string")

    return errors


def validate_knowledge_graph_response(data: Any) -> List[str]:
    """
    Validate the LLM response structure for KnowledgeGraph extraction.

    Expected structure:
    {
        "nodes": [{"name": str, "type": str, "description": str}],
        "relationships": [{"source": str, "target": str, "type": str}]
    }

    Returns a list of validation errors (empty if valid).
    """
    errors = []

    if not isinstance(data, dict):
        errors.append("Response must be a dictionary")
        return errors

    # Validate nodes
    if "nodes" not in data:
        errors.append("Missing 'nodes' key")
    elif not isinstance(data["nodes"], list):
        errors.append("'nodes' must be a list")
    else:
        for i, node in enumerate(data["nodes"]):
            if not isinstance(node, dict):
                errors.append(f"Node at index {i} must be a dictionary")
                continue

            if "name" not in node:
                errors.append(f"Node at index {i} missing 'name'")
            elif not isinstance(node["name"], str) or not node["name"].strip():
                errors.append(f"Node at index {i}: 'name' must be a non-empty string")

            if "type" not in node:
                errors.append(f"Node at index {i} missing 'type'")
            elif not isinstance(node["type"], str) or not node["type"].strip():
                errors.append(f"Node at index {i}: 'type' must be a non-empty string")

    # Validate relationships
    if "relationships" not in data:
        errors.append("Missing 'relationships' key")
    elif not isinstance(data["relationships"], list):
        errors.append("'relationships' must be a list")
    else:
        for i, rel in enumerate(data["relationships"]):
            if not isinstance(rel, dict):
                errors.append(f"Relationship at index {i} must be a dictionary")
                continue

            if "source" not in rel:
                errors.append(f"Relationship at index {i} missing 'source'")
            elif not isinstance(rel["source"], str) or not rel["source"].strip():
                errors.append(f"Relationship at index {i}: 'source' must be a non-empty string")

            if "target" not in rel:
                errors.append(f"Relationship at index {i} missing 'target'")
            elif not isinstance(rel["target"], str) or not rel["target"].strip():
                errors.append(f"Relationship at index {i}: 'target' must be a non-empty string")

            if "type" not in rel:
                errors.append(f"Relationship at index {i} missing 'type'")
            elif not isinstance(rel["type"], str) or not rel["type"].strip():
                errors.append(f"Relationship at index {i}: 'type' must be a non-empty string")

    return errors


def sanitize_entity_name(name: str) -> str:
    """Sanitize entity names for use as Neo4j node IDs."""
    # Replace spaces with underscores
    name = name.replace(" ", "_")
    # Remove special characters except underscores
    name = re.sub(r'[^\w]', '', name)
    # Ensure it doesn't start with a number
    if name and name[0].isdigit():
        name = f"entity_{name}"
    return name


def sanitize_relationship_type(rel_type: str) -> str:
    """Sanitize relationship types for Neo4j."""
    # Replace spaces with underscores
    rel_type = rel_type.replace(" ", "_")
    # Remove special characters except underscores
    rel_type = re.sub(r'[^\w]', '', rel_type)
    # Ensure it doesn't start with a number
    if rel_type and rel_type[0].isdigit():
        rel_type = f"REL_{rel_type}"
    return rel_type.upper()
