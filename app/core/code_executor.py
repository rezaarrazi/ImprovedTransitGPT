"""Code execution with sandbox support using LangChain"""
import re
import copy
import gc
import threading
import psutil
from typing import Dict, Any, Optional
from langchain_experimental.tools import PythonREPLTool
from app.utils.constants import TIMEOUT_SECONDS


class PropagatingThread(threading.Thread):
    """Thread that propagates exceptions"""
    
    def run(self):
        self.exc = None
        self.ret = None
        try:
            # Set CPU affinity to use only 80% of available cores
            process = psutil.Process()
            num_cores = psutil.cpu_count()
            cores_to_use = max(1, int(num_cores * 0.8))
            available_cores = list(range(cores_to_use))
            process.cpu_affinity(available_cores)
            
            self.ret = self._target(*self._args, **self._kwargs)
        except BaseException as e:
            self.exc = e
        finally:
            # Reset CPU affinity
            process.cpu_affinity(list(range(psutil.cpu_count())))

    def join(self, timeout=None):
        super().join(timeout)
        if self.exc:
            raise self.exc
        return self.ret


class CodeExecutor:
    """Execute Python code in a sandboxed environment"""
    
    def __init__(self, file_mapping: Dict[str, Dict[str, str]], current_loader=None):
        self.file_mapping = file_mapping
        self.current_loader = current_loader
        self.python_repl = PythonREPLTool()
        
    def execute(
        self, 
        code: str, 
        timeout_seconds: int = TIMEOUT_SECONDS,
        feed=None
    ) -> Dict[str, Any]:
        """
        Execute Python code and return result
        
        Args:
            code: Python code string (may contain markdown code blocks)
            timeout_seconds: Maximum execution time
            feed: GTFS feed object to make available
            
        Returns:
            Dictionary with execution results
        """
        # Extract executable code from markdown code blocks (if present)
        # The tool might receive raw code or markdown-wrapped code
        executable_code = re.findall(r"```python\n(.*?)```", code, re.DOTALL)
        
        if executable_code:
            # Code is wrapped in markdown blocks, extract it
            code = executable_code[0]
        else:
            # Check if it's raw code (starts with Python-like syntax) or just text
            # If it looks like code (contains Python keywords, assignments, etc.), treat it as code
            code_like_patterns = [
                r'\b(import|from|def|class|if|for|while|try|except|return|result\s*=)',
                r'feed\.',
                r'pd\.|np\.|gpd\.',
            ]
            looks_like_code = any(re.search(pattern, code, re.IGNORECASE) for pattern in code_like_patterns)
            
            if not looks_like_code:
                # This is likely just text, not code
                return {
                    "code_output": code,
                    "eval_success": False,
                    "error_message": "No Python code found. The input appears to be plain text, not executable Python code.",
                    "only_text": True,
                }
            # Otherwise, treat the raw code as executable (no extraction needed)
        
        # Prepare execution namespace
        import_namespace = self._get_import_namespace()
        
        # Get feed - prefer provided feed, then current loader's feed
        feed_to_use = feed
        if feed_to_use is None and self.current_loader and hasattr(self.current_loader, 'feed'):
            feed_to_use = self.current_loader.feed
        
        nm = {
            **globals(),
            **import_namespace,
            "feed": copy.deepcopy(feed_to_use) if feed_to_use else None,
        }
        
        try:
            execution_result = None
            
            def execute_code():
                nonlocal execution_result
                exec(code, nm)
                execution_result = nm.get("result")
                gc.collect()
            
            thread = PropagatingThread(target=execute_code)
            thread.daemon = True
            thread.start()
            thread.join(timeout=timeout_seconds)
            
            gc.collect()
            
            if thread.is_alive():
                raise TimeoutError(f"Code execution timed out after {timeout_seconds} seconds")
            
            if execution_result is None:
                raise Exception(
                    "Code execution did not return a result. "
                    "Please ensure the `result` variable is assigned"
                )
            
            return {
                "code_output": execution_result,
                "eval_success": True,
                "error_message": None,
                "only_text": False,
            }
            
        except TimeoutError as te:
            return {
                "code_output": None,
                "eval_success": False,
                "error_message": f"TimeoutError: {str(te)}",
                "only_text": False,
            }
        except Exception as e:
            try:
                error_message = self._get_detailed_error_info(e, code)
                # Ensure error_message is never None or empty
                if not error_message or error_message.strip() == "":
                    error_message = f"{type(e).__name__}: {str(e)}"
            except Exception as inner_e:
                # Fallback if error info extraction fails
                error_message = f"{type(e).__name__}: {str(e)}"
            
            return {
                "code_output": None,
                "eval_success": False,
                "error_message": error_message,
                "only_text": False,
            }
    
    def _get_import_namespace(self) -> Dict[str, Any]:
        """Get namespace with all required imports"""
        import pandas as pd
        import numpy as np
        import geopandas as gpd
        import json
        import math
        from shapely.geometry import Point, LineString, Polygon
        from geopy.distance import geodesic
        import folium
        import plotly.express as px
        import plotly.graph_objects as go
        import matplotlib.pyplot as plt
        from thefuzz import fuzz, process
        from app.utils.find_stops import (
            find_stops_by_full_name,
            find_stops_by_street,
            find_stops_by_intersection,
            find_stops_by_address,
            find_nearby_stops,
            find_route,
            get_geo_location,
        )
        
        return {
            "pd": pd,
            "np": np,
            "gpd": gpd,
            "json": json,
            "math": math,
            "Point": Point,
            "LineString": LineString,
            "Polygon": Polygon,
            "geodesic": geodesic,
            "folium": folium,
            "px": px,
            "go": go,
            "plt": plt,
            "fuzz": fuzz,
            "process": process,
            "find_stops_by_full_name": find_stops_by_full_name,
            "find_stops_by_street": find_stops_by_street,
            "find_stops_by_intersection": find_stops_by_intersection,
            "find_stops_by_address": find_stops_by_address,
            "find_nearby_stops": find_nearby_stops,
            "find_route": find_route,
            "get_geo_location": get_geo_location,
        }
    
    def _get_detailed_error_info(self, error: Exception, code: str) -> str:
        """Get detailed error information"""
        import sys
        import traceback
        
        try:
            exc_type, exc_value, exc_traceback = sys.exc_info()
            
            # Basic error info
            error_type = type(error).__name__
            error_msg = str(error) if error else "Unknown error"
            
            # Try to get traceback info
            tb = None
            if exc_traceback:
                try:
                    tb = traceback.extract_tb(exc_traceback)
                except:
                    pass
            
            # Find the last frame that refers to our code
            relevant_code = "Unable to locate relevant code snippet"
            if tb:
                relevant_frame = next(
                    (frame for frame in reversed(tb) if frame.filename == "<string>"), None
                )
                
                if relevant_frame:
                    try:
                        line_no = relevant_frame.lineno
                        code_lines = code.split("\n")
                        start_line = max(0, line_no - 3)
                        end_line = min(len(code_lines), line_no + 2)
                        relevant_code = "\n".join(
                            f"{i+start_line+1}: {line}"
                            for i, line in enumerate(code_lines[start_line:end_line])
                        )
                    except:
                        pass
            
            error_info = [
                f"Error Type: {error_type}",
                f"Error Message: {error_msg}",
                "Relevant Code:",
                relevant_code,
            ]
            
            return "\n".join(error_info)
        except Exception as e:
            # Ultimate fallback
            return f"{type(error).__name__}: {str(error)}"
    
    def update_loader(self, loader):
        """Update the current GTFS loader"""
        self.current_loader = loader

