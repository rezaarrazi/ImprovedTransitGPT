# Improved TransitGPT

An improved version of TransitGPT built with LangChain, FastAPI, and Chainlit. This application provides an interactive interface for querying and analyzing GTFS (General Transit Feed Specification) transit data using natural language.

## Features

- **Multi-Agent Architecture**: Orchestrator coordinates specialized GTFS and Summary agents
- **Interactive Chat Interface**: Chainlit-based UI with real-time streaming
- **Code Generation**: LLM-powered Python code generation for GTFS analysis
- **Automatic Retry Logic**: Automatically retries failed code execution (configurable, default: 3 attempts)
- **Sandbox Execution**: Safe code execution using LangChain sandbox
- **Visualization Support**: Generate maps (Folium), plots (Plotly/Matplotlib), and tables
- **Multiple LLM Support**: OpenAI, Anthropic Claude, Google Gemini
- **Memory Management**: Checkpoint-based conversation memory
- **Tool Visualization**: Real-time tool call visualization in UI
- **Streaming Responses**: Token-by-token streaming of LLM responses
- **LangGraph Studio Support**: Debug and visualize agent workflows

## Architecture

- **Multi-Agent System**: Orchestrator Agent coordinates GTFS Agent and Summary Agent
- **GTFS Agent**: Specialized agent that generates Python code, executes it via sandbox, and outputs structured JSON
- **Summary Agent**: Processes GTFS results and generates user-friendly responses with visualization capabilities
- **Backend**: FastAPI for API endpoints
- **UI**: Chainlit for interactive chat interface
- **Agent Framework**: LangGraph for multi-agent orchestration
- **Code Execution**: LangChain experimental sandbox
- **Memory**: LangChain checkpoint memory system

See `docs/agent_architecture.md` for detailed architecture diagrams and `docs/retry_logic.md` for retry mechanism documentation.

## Setup

### Prerequisites

- Python 3.12+ (specified in `.python-version`)
- [uv](https://github.com/astral-sh/uv) package manager
- GTFS feed data files
- API keys for LLM providers (OpenAI, Anthropic, or Google)

### Installation

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Or using pip:
   ```bash
   pip install uv
   ```

2. **Clone and navigate to the project**:
   ```bash
   cd ImprovedTransitGPT
   ```

3. **Install dependencies using uv**:
   ```bash
   uv sync
   ```
   
   This will:
   - Create a virtual environment automatically
   - Install all dependencies from `pyproject.toml`
   - Use the locked versions from `uv.lock` for reproducibility

4. **Set up environment variables**:
   Create a `.env` file (or set environment variables):
   ```bash
   OPENAI_API_KEY=your_key_here
   ANTHROPIC_API_KEY=your_key_here
   GEMINI_API_KEY=your_key_here
   GMAP_API=your_key_here  # Optional, for geocoding
   ```

5. **Set up GTFS data**:
   - Place GTFS zip files in `gtfs_data/` directory
   - Update `gtfs_data/file_mapping.json` with your feeds
   - Generate pickled feeds (if needed)

6. **Run the application**:
   
   Using uv (recommended):
   ```bash
   uv run uvicorn app.main:app --reload
   ```
   
   This will start both the FastAPI backend and Chainlit UI:
   - API endpoints: `http://localhost:8000/api/*`
   - Chainlit UI: `http://localhost:8000/chainlit`
   - Health check: `http://localhost:8000/health`
   
   Or run Chainlit standalone (if you only need the UI):
   ```bash
   uv run chainlit run app/chainlit_app.py
   ```

## Running in LangGraph Studio

You can also run and debug the multi-agent system in LangGraph Studio for visualization and testing:

1. **Start LangGraph Studio**:
   ```bash
   uv run langgraph dev
   ```

2. **Open LangGraph Studio**:
   - Navigate to [https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024](https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024)
   - Select the `transit_multi_agent` graph

3. **Test queries**: Use the input format:
   ```json
   {
     "messages": [{"role": "user", "content": "How many bus routes are in the system?"}]
   }
   ```

The graph automatically loads the first available GTFS feed and uses your configured LLM. See `LANGGRAPH_STUDIO.md` for detailed documentation.

## Usage

1. **Start the application**: Run Chainlit app
2. **Select GTFS feed**: Choose from available feeds in settings
3. **Select LLM model**: Choose your preferred model
4. **Ask questions**: Type natural language questions about transit data
5. **View results**: See code generation, execution, and visualizations in real-time

## Project Structure

```
ImprovedTransitGPT/
├── app/
│   ├── agents/          # LLM agents (transit, moderation, summary)
│   ├── api/             # FastAPI routes and models
│   ├── chainlit_app.py  # Chainlit UI application
│   ├── core/            # Core components (loader, executor, memory, visualization)
│   ├── prompts/         # System prompts and few-shot examples
│   ├── tools/           # LangChain tools (GTFS tools, sandbox)
│   ├── utils/           # Utility functions
│   └── main.py          # FastAPI application
├── gtfs_data/           # GTFS feed files
├── data/                # Few-shot examples and sample questions
├── pyproject.toml       # Project configuration and dependencies
├── uv.lock              # Locked dependency versions
└── .python-version      # Python version specification
```

## Key Components

### Agents
- **Orchestrator Agent**: Main supervisor that routes between agents using LangGraph
- **GTFS Agent**: Specialized agent for GTFS data queries, code generation, and execution
- **Summary Agent**: Generates user-friendly summaries with visualization tools
- **Moderation Agent**: Query moderation and filtering

### Tools
- **GTFS Tools**: Find stops, routes, geocoding, etc.
- **Sandbox Tool**: Safe Python code execution

### Core
- **GTFSLoader**: Load and process GTFS feeds
- **CodeExecutor**: Execute Python code in sandbox
- **CheckpointMemory**: Conversation memory management
- **VisualizationHandler**: Process and display visualizations

## Configuration

Edit `app/utils/constants.py` to adjust:
- Timeout settings
- LLM temperature
- Few-shot example limits
- Maximum messages

## Development

### Running Tests
```bash
uv run pytest
```

### Adding Dependencies
To add a new dependency:
```bash
uv add package-name
```

To add a development dependency:
```bash
uv add --dev package-name
```

### Updating Dependencies
To update all dependencies to their latest compatible versions:
```bash
uv sync --upgrade
```

### Code Style
Follow PEP 8 guidelines.

## License

Copyright © 2024 Urban Traffic & Economics Lab (UTEL)

## Acknowledgments

Based on the original TransitGPT project. Improved with:
- LangChain for agent framework
- Chainlit for better UI/UX
- FastAPI for API backend
- Enhanced streaming and visualization support

