"""Visualization tools for Summary Agent"""
from typing import Dict, Any, Optional, List
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import folium
from app.core.visualization import VisualizationHandler


def create_plot_tool(
    data: Dict[str, Any],
    plot_type: str = "bar",
    x: Optional[str] = None,
    y: Optional[str] = None,
    title: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Create a plotly visualization from data.
    
    Args:
        data: Dictionary containing data to plot (can be DataFrame dict, list of dicts, etc.)
        plot_type: Type of plot ('bar', 'line', 'scatter', 'histogram', etc.)
        x: Column name or key for x-axis
        y: Column name or key for y-axis
        title: Plot title
        **kwargs: Additional plotly express parameters
        
    Returns:
        Dictionary with 'plot' key containing plotly figure
    """
    try:
        # Convert data to DataFrame if needed
        if isinstance(data, dict):
            # Check if it's already a DataFrame-like structure
            if isinstance(data.get('data'), list) or isinstance(data.get('data'), dict):
                df = pd.DataFrame(data.get('data', []))
            elif 'dataframe' in data:
                if isinstance(data['dataframe'], pd.DataFrame):
                    df = data['dataframe']
                else:
                    df = pd.DataFrame(data['dataframe'])
            else:
                # Try to create DataFrame from dict
                df = pd.DataFrame([data]) if data else pd.DataFrame()
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            return {"error": "Invalid data format for plotting"}
        
        if df.empty:
            return {"error": "Empty data provided for plotting"}
        
        # Create plot based on type
        if plot_type == "bar":
            fig = px.bar(df, x=x, y=y, title=title, **kwargs)
        elif plot_type == "line":
            fig = px.line(df, x=x, y=y, title=title, **kwargs)
        elif plot_type == "scatter":
            fig = px.scatter(df, x=x, y=y, title=title, **kwargs)
        elif plot_type == "histogram":
            fig = px.histogram(df, x=x, title=title, **kwargs)
        elif plot_type == "box":
            fig = px.box(df, x=x, y=y, title=title, **kwargs)
        else:
            # Default to bar chart
            fig = px.bar(df, x=x, y=y, title=title, **kwargs)
        
        # Update layout for better readability
        fig.update_layout(
            title=title or "Plot",
            xaxis_title=x or "X",
            yaxis_title=y or "Y",
        )
        
        return {"plot": fig}
        
    except Exception as e:
        return {"error": f"Failed to create plot: {str(e)}"}


def create_map_tool(
    locations: List[Dict[str, Any]],
    center_lat: Optional[float] = None,
    center_lon: Optional[float] = None,
    zoom_start: int = 10,
    map_type: str = "markers",
    **kwargs
) -> Dict[str, Any]:
    """
    Create a folium map visualization.
    
    Args:
        locations: List of location dicts with 'lat' and 'lon' keys, or list of [lat, lon] pairs
        center_lat: Center latitude (auto-calculated if not provided)
        center_lon: Center longitude (auto-calculated if not provided)
        zoom_start: Initial zoom level
        map_type: Type of map elements ('markers', 'route', 'heatmap')
        **kwargs: Additional folium parameters
        
    Returns:
        Dictionary with 'map' key containing folium map
    """
    try:
        if not locations:
            return {"error": "No locations provided for map"}
        
        # Extract coordinates
        coords = []
        for loc in locations:
            if isinstance(loc, dict):
                if 'lat' in loc and 'lon' in loc:
                    coords.append([loc['lat'], loc['lon']])
                elif 'latitude' in loc and 'longitude' in loc:
                    coords.append([loc['latitude'], loc['longitude']])
            elif isinstance(loc, (list, tuple)) and len(loc) >= 2:
                coords.append([float(loc[0]), float(loc[1])])
        
        if not coords:
            return {"error": "Could not extract coordinates from locations"}
        
        # Calculate center if not provided
        if center_lat is None or center_lon is None:
            center_lat = sum(c[0] for c in coords) / len(coords)
            center_lon = sum(c[1] for c in coords) / len(coords)
        
        # Create map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom_start,
            tiles="CartoDB Positron",
        )
        
        # Add markers or route
        if map_type == "markers":
            for i, coord in enumerate(coords):
                popup_text = kwargs.get('popup', f"Location {i+1}")
                if isinstance(popup_text, list) and i < len(popup_text):
                    popup_text = popup_text[i]
                folium.Marker(
                    location=coord,
                    popup=popup_text,
                ).add_to(m)
        elif map_type == "route":
            if len(coords) > 1:
                folium.PolyLine(
                    locations=coords,
                    color=kwargs.get('color', 'blue'),
                    weight=kwargs.get('weight', 3),
                ).add_to(m)
        
        return {"map": m}
        
    except Exception as e:
        return {"error": f"Failed to create map: {str(e)}"}


def process_visualization_tool(
    visualization_data: Dict[str, Any],
    action: str = "prepare"
) -> Dict[str, Any]:
    """
    Process existing visualizations from GTFS agent output.
    
    Args:
        visualization_data: Dictionary containing visualization data (from GTFS result)
        action: Action to perform ('prepare', 'extract', 'convert')
        
    Returns:
        Processed visualization data
    """
    try:
        handler = VisualizationHandler()
        
        if action == "prepare":
            # Prepare visualization for display
            return handler.prepare_for_display(visualization_data)
        elif action == "extract":
            # Extract visualization components
            processed = handler.process_result(visualization_data)
            return {
                "type": processed["type"],
                "data": processed["data"],
            }
        elif action == "convert":
            # Convert visualization to different format
            if "map" in visualization_data:
                map_obj = visualization_data["map"]
                if handler.is_folium_map(map_obj):
                    return {
                        "html": handler.folium_to_html(map_obj),
                        "type": "folium_map",
                    }
            elif "plot" in visualization_data:
                plot_obj = visualization_data["plot"]
                if handler.is_plotly_figure(plot_obj):
                    return {
                        "json": handler.plotly_to_json(plot_obj),
                        "type": "plotly",
                    }
                elif handler.is_matplotlib_figure(plot_obj):
                    return {
                        "image": handler.matplotlib_to_base64(plot_obj),
                        "type": "matplotlib",
                    }
            return {"error": "No recognized visualization found"}
        else:
            return {"error": f"Unknown action: {action}"}
            
    except Exception as e:
        return {"error": f"Failed to process visualization: {str(e)}"}


def get_visualization_tools() -> List:
    """Get all visualization tools as functions"""
    return [
        create_plot_tool,
        create_map_tool,
        process_visualization_tool,
    ]

