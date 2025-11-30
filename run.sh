#!/bin/bash
# Startup script for Improved TransitGPT

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Load environment variables from .env if it exists
if [ -f ".env" ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Run Chainlit app
chainlit run app/chainlit_app.py --port 8000

