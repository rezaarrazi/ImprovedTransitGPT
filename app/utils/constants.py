"""Constants and configuration for Improved TransitGPT"""
import json
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent.parent
GTFS_DATA_DIR = BASE_DIR / "gtfs_data"
DATA_DIR = BASE_DIR / "data"

# Timeout for code execution (5 minutes)
TIMEOUT_SECONDS = 5 * 60

# File locations
FILE_MAPPING_LOC = GTFS_DATA_DIR / "file_mapping.json"
FEW_SHOT_EXAMPLES_FILE = DATA_DIR / "few_shot.yaml"
FEW_SHOT_EXAMPLES_FILE_VIZ = DATA_DIR / "few_shot_viz.yaml"
SAMPLE_QUESTIONS_FILE = DATA_DIR / "sample_questions.json"

# Few-shot example settings
FEW_SHOT_EXAMPLE_LIMIT = 3
FEW_SHOT_SIMILARITY_THRESHOLD = 0.25

# LLM Hyperparameters
MAX_MESSAGES = 16
MAIN_LLM_TEMPERATURE = 0.2
MAIN_LLM_RETRY_TEMPERATURE = 0.4

# Model configurations (configurable via environment variables)
DEFAULT_MAIN_LLM = os.getenv("DEFAULT_MAIN_LLM", "gpt-4o")
SUPERVISOR_LLM = os.getenv("SUPERVISOR_LLM", "gpt-4o-mini")
SUMMARY_LLM = os.getenv("SUMMARY_LLM", "gpt-4o-mini")
MODERATION_LLM = os.getenv("MODERATION_LLM", "gpt-4o")

# LLM Temperature settings
SUMMARY_LLM_TEMPERATURE = float(os.getenv("SUMMARY_LLM_TEMPERATURE", "0.7"))
MODERATION_LLM_TEMPERATURE = float(os.getenv("MODERATION_LLM_TEMPERATURE", "0.5"))
SUPERVISOR_LLM_TEMPERATURE = float(os.getenv("SUPERVISOR_LLM_TEMPERATURE", "0.1"))
MODERATION_LLM_MAX_TOKENS = int(os.getenv("MODERATION_LLM_MAX_TOKENS", "2"))

# Output limits
MAX_CHARS = 2000
MAX_ROWS = 20

# Load file mapping
def load_file_mapping():
    """Load GTFS file mapping"""
    if FILE_MAPPING_LOC.exists():
        with open(FILE_MAPPING_LOC, "r") as f:
            return json.load(f)
    return {}

FILE_MAPPING = load_file_mapping()

# Available LLMs based on API keys
def get_available_llms():
    """Get list of available LLM models based on API keys"""
    llms = []
    
    if os.getenv("OPENAI_API_KEY"):
        llms.extend(["gpt-4o", "gpt-4o-mini"])
    
    if os.getenv("ANTHROPIC_API_KEY"):
        llms.extend([
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022"
        ])
    
    if os.getenv("GEMINI_API_KEY"):
        llms.extend([
            "gemini-2.0-flash-exp",
            "gemini-2.0-flash-thinking-exp-1219"
        ])
    
    return llms

AVAILABLE_LLMS = get_available_llms()

# GBFS Configuration
DEFAULT_GBFS_URL = os.getenv("GBFS_URL", "https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json")

