"""Research assistant agent package."""

# Keep the main graph builder easy to import from the package.
from .graph import build_research_graph

__all__ = ["build_research_graph"]
