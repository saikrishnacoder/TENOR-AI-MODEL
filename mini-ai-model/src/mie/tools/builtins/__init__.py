"""Built-in MIE tools: the complete allowlist registered by ``build_default_registry``."""

from __future__ import annotations

from mie.tools.builtins.calculator import build_calculator_tool
from mie.tools.builtins.datetime_tool import build_datetime_tool
from mie.tools.builtins.document_reader import build_document_reader_tool
from mie.tools.builtins.file_metadata import build_file_metadata_tool
from mie.tools.builtins.json_processor import build_json_processor_tool
from mie.tools.builtins.knowledge_search import build_knowledge_search_tool
from mie.tools.registry import ToolRegistry


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(build_calculator_tool())
    registry.register(build_datetime_tool())
    registry.register(build_file_metadata_tool())
    registry.register(build_document_reader_tool())
    registry.register(build_json_processor_tool())
    registry.register(build_knowledge_search_tool())
    return registry
