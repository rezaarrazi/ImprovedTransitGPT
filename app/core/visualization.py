"""Visualization handling and rendering"""
import io
import base64
from typing import Any, Dict, Optional
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from folium import Map
import plotly.io as pio


class VisualizationHandler:
    """Handle visualization outputs and convert to displayable formats"""
    
    @staticmethod
    def process_result(result: Any) -> Dict[str, Any]:
        """
        Process execution result and extract visualizations
        
        Returns:
            Dictionary with visualization data and type
        """
        if not isinstance(result, dict):
            return {"type": "text", "data": str(result)}
        
        viz_data = {}
        
        # Check for map (Folium)
        if "map" in result:
            viz_data["map"] = result["map"]
        
        # Check for plot (Plotly or Matplotlib)
        if "plot" in result:
            viz_data["plot"] = result["plot"]
        
        # Check for dataframe
        if "dataframe" in result:
            viz_data["dataframe"] = result["dataframe"]
        
        # Check for answer
        if "answer" in result:
            viz_data["answer"] = result["answer"]
        
        # Check for additional_info
        if "additional_info" in result:
            viz_data["additional_info"] = result["additional_info"]
        
        return {
            "type": "mixed" if len(viz_data) > 1 else "text",
            "data": viz_data,
            "original": result
        }
    
    @staticmethod
    def is_folium_map(obj: Any) -> bool:
        """Check if object is a Folium map"""
        return isinstance(obj, Map)
    
    @staticmethod
    def is_plotly_figure(obj: Any) -> bool:
        """Check if object is a Plotly figure"""
        return isinstance(obj, go.Figure)
    
    @staticmethod
    def is_matplotlib_figure(obj: Any) -> bool:
        """Check if object is a Matplotlib figure"""
        return isinstance(obj, plt.Figure)
    
    @staticmethod
    def folium_to_html(map_obj: Map) -> str:
        """Convert Folium map to HTML string"""
        return map_obj._repr_html_()
    
    @staticmethod
    def plotly_to_json(fig: go.Figure) -> Dict:
        """Convert Plotly figure to JSON"""
        return fig.to_dict()
    
    @staticmethod
    def matplotlib_to_base64(fig: plt.Figure) -> str:
        """Convert Matplotlib figure to base64 encoded PNG"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_data = base64.b64encode(buf.read()).decode()
        return img_data
    
    @staticmethod
    def dataframe_to_dict(df: pd.DataFrame) -> Dict:
        """Convert DataFrame to dictionary"""
        return df.to_dict(orient='records')
    
    @staticmethod
    def prepare_for_display(result: Any) -> Dict[str, Any]:
        """Prepare visualization result for display in Chainlit"""
        processed = VisualizationHandler.process_result(result)
        
        display_data = {
            "type": processed["type"],
            "elements": []
        }
        
        if processed["type"] == "text":
            display_data["text"] = str(processed["data"])
            return display_data
        
        data = processed["data"]
        
        # Handle map
        if "map" in data:
            map_obj = data["map"]
            if VisualizationHandler.is_folium_map(map_obj):
                display_data["elements"].append({
                    "type": "folium_map",
                    "html": VisualizationHandler.folium_to_html(map_obj)
                })
        
        # Handle plot
        if "plot" in data:
            plot_obj = data["plot"]
            if VisualizationHandler.is_plotly_figure(plot_obj):
                display_data["elements"].append({
                    "type": "plotly",
                    "figure": plot_obj
                })
            elif VisualizationHandler.is_matplotlib_figure(plot_obj):
                display_data["elements"].append({
                    "type": "matplotlib",
                    "image": VisualizationHandler.matplotlib_to_base64(plot_obj)
                })
        
        # Handle dataframe
        if "dataframe" in data:
            df = data["dataframe"]
            if isinstance(df, pd.DataFrame):
                display_data["elements"].append({
                    "type": "dataframe",
                    "data": df
                })
        
        # Handle text answers
        if "answer" in data:
            display_data["answer"] = str(data["answer"])
        
        if "additional_info" in data:
            display_data["additional_info"] = str(data["additional_info"])
        
        return display_data

