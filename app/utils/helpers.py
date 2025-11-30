"""Helper utility functions"""
import json
import zipfile
import numpy as np
import io
import base64
import pytz
from datetime import datetime
from typing import Any
import pandas as pd


def get_current_time():
    """Get current time in Chicago timezone"""
    chicago_tz = pytz.timezone("America/Chicago")
    return datetime.now(chicago_tz)


def list_files_in_zip(zip_path: str) -> list:
    """List all files in a zip archive"""
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        return zip_ref.namelist()


def summarize_large_output(output: Any, max_rows: int = 20, max_chars: int = 2000) -> str:
    """Summarize large output for display"""
    if output is None:
        return "None"
    
    if isinstance(output, pd.DataFrame):
        if len(output) > max_rows:
            summary = f"DataFrame with {len(output)} rows, {len(output.columns)} columns\n"
            summary += f"First {max_rows} rows:\n"
            summary += str(output.head(max_rows))
        else:
            summary = str(output)
    elif isinstance(output, dict):
        summary = json.dumps(output, indent=2, default=str)
    elif isinstance(output, (list, tuple)):
        if len(output) > max_rows:
            summary = f"List with {len(output)} items. First {max_rows}:\n"
            summary += str(output[:max_rows])
        else:
            summary = str(output)
    else:
        summary = str(output)
    
    if len(summary) > max_chars:
        summary = summary[:max_chars] + "... (truncated)"
    
    return summary


def combine_token_usage(usage_list: list) -> dict:
    """Combine multiple token usage dictionaries"""
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usage_list:
        if usage:
            for key in total:
                total[key] += usage.get(key, 0)
    return total


def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 string"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def plotly_fig_to_base64(fig) -> str:
    """Convert plotly figure to base64 string"""
    img_bytes = pio.to_image(fig, format='png')
    return base64.b64encode(img_bytes).decode()

