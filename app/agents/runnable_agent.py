"""Runnable agent for LangGraph Studio"""
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from langchain_core.messages import HumanMessage
from app.agents.multi_agent_graph import MultiAgentGraph
from app.core.gtfs_loader import GTFSLoader
from app.core.code_executor import CodeExecutor
from app.prompts.templates import generate_system_prompt
from app.utils.constants import (
    FILE_MAPPING,
    AVAILABLE_LLMS,
    DEFAULT_GBFS_URL,
    DEFAULT_MAIN_LLM,
)
import os
import logging

logger = logging.getLogger(__name__)


def create_graph():
    """
    Create and compile the multi-agent graph for LangGraph Studio.
    This function initializes the graph with default settings.
    """
    # Check for API keys
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "No API key found. Please set one of: OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY "
            "in your .env file or environment variables."
        )
    
    # Get default values
    default_gtfs = list(FILE_MAPPING.keys())[0] if FILE_MAPPING else None
    default_model = AVAILABLE_LLMS[0] if AVAILABLE_LLMS else DEFAULT_MAIN_LLM
    allow_viz = os.getenv("ALLOW_VIZ", "false").lower() == "true"
    
    if not default_gtfs or default_gtfs not in FILE_MAPPING:
        raise ValueError(
            f"No GTFS feed available. Please configure FILE_MAPPING. "
            f"Available feeds: {list(FILE_MAPPING.keys()) if FILE_MAPPING else 'None'}"
        )
    
    logger.info(f"Initializing graph with GTFS feed: {default_gtfs}, model: {default_model}")
    
    # Load GTFS feed
    feed_info = FILE_MAPPING[default_gtfs]
    loader = GTFSLoader(
        gtfs=default_gtfs,
        gtfs_path=feed_info["file_loc"],
        distance_unit=feed_info["distance_unit"],
    )
    
    if not loader.load_feed():
        raise ValueError(f"Failed to load GTFS feed: {default_gtfs}")
    
    loader.load_all_tables()
    logger.info(f"GTFS feed loaded successfully: {default_gtfs}")
    
    # Initialize code executor
    code_executor = CodeExecutor(FILE_MAPPING, current_loader=loader)
    
    # Generate system prompt
    system_prompt = generate_system_prompt(loader, allow_viz)
    
    # Get max retries from environment or use default
    max_retries = int(os.getenv("MAX_RETRIES", "3"))
    
    # Get GBFS URL from environment or use default
    gbfs_url = os.getenv("GBFS_URL", DEFAULT_GBFS_URL)
    
    # Create multi-agent graph
    multi_agent_graph = MultiAgentGraph(
        model=default_model,
        system_prompt=system_prompt,
        code_executor=code_executor,
        allow_viz=allow_viz,
        max_retries=max_retries,
        gbfs_url=gbfs_url,
    )
    
    logger.info("Multi-agent graph compiled successfully")
    return multi_agent_graph.compiled_graph


# Create the graph instance for LangGraph Studio
# This will be imported by LangGraph Studio when langgraph.json references it
# Note: The .env file should be loaded by load_dotenv() above, but LangGraph Studio
# also loads it via langgraph.json "env": ".env" setting
try:
    graph = create_graph()
    logger.info("Graph created successfully for LangGraph Studio")
except ValueError as e:
    # Provide helpful error message for missing configuration
    error_msg = str(e)
    if "API key" in error_msg or "OPENAI_API_KEY" in error_msg:
        logger.error(
            f"Configuration Error: {error_msg}\n"
            "Please create a .env file in the project root with your API key:\n"
            "  OPENAI_API_KEY=sk-...\n"
            "  # or\n"
            "  ANTHROPIC_API_KEY=...\n"
            "  # or\n"
            "  GOOGLE_API_KEY=..."
        )
    raise
except Exception as e:
    logger.error(f"Failed to create graph: {e}", exc_info=True)
    raise

