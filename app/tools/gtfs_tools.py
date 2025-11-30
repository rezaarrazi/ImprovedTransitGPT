"""GTFS tools as plain functions for LangGraph"""
from typing import Optional
from app.utils.find_stops import (
    find_stops_by_full_name,
    find_stops_by_street,
    find_stops_by_intersection,
    find_stops_by_address,
    find_nearby_stops,
    find_route,
    get_geo_location,
)


def create_find_stops_by_full_name(feed):
    """Create a function to find stops by full name with feed bound"""
    def find_stops_by_full_name_tool(name: str, threshold: int = 80) -> str:
        """
        Find stops by their full name. Uses fuzzy matching to handle variations.
        Args:
            name: Stop name to search for
            threshold: Matching threshold (default 80)
        Returns: DataFrame with matching stops as string
        """
        if not feed:
            return "Error: GTFS feed not loaded"
        result = find_stops_by_full_name(feed, name, threshold)
        return result.to_string() if hasattr(result, 'to_string') else str(result)
    return find_stops_by_full_name_tool


def create_find_stops_by_street(feed):
    """Create a function to find stops by street with feed bound"""
    def find_stops_by_street_tool(street_root: str, threshold: int = 80) -> str:
        """
        Find stops on a street by searching for the street name root.
        Args:
            street_root: Root word of street name (e.g., 'Main' for 'Main St')
            threshold: Matching threshold (default 80)
        Returns: DataFrame with matching stops as string
        """
        if not feed:
            return "Error: GTFS feed not loaded"
        result = find_stops_by_street(feed, street_root, threshold)
        return result.to_string() if hasattr(result, 'to_string') else str(result)
    return find_stops_by_street_tool


def create_find_stops_by_intersection(feed):
    """Create a function to find stops by intersection with feed bound"""
    def find_stops_by_intersection_tool(street1_root: str, street2_root: str, threshold: int = 80) -> str:
        """
        Find stops at the intersection of two streets.
        Args:
            street1_root: First street name root
            street2_root: Second street name root
            threshold: Matching threshold (default 80)
        Returns: DataFrame with matching stops as string
        """
        if not feed:
            return "Error: GTFS feed not loaded"
        result = find_stops_by_intersection(feed, street1_root, street2_root, threshold)
        return result.to_string() if hasattr(result, 'to_string') else str(result)
    return find_stops_by_intersection_tool


def create_find_stops_by_address(feed):
    """Create a function to find stops by address with feed bound"""
    def find_stops_by_address_tool(address: str, radius_meters: float = 200, max_stops: int = 5) -> str:
        """
        Find stops near a specific address by geocoding the address.
        Args:
            address: Full address string
            radius_meters: Search radius in meters (default 200)
            max_stops: Maximum stops to return (default 5)
        Returns: String with matched address and DataFrame with stops
        """
        if not feed:
            return "Error: GTFS feed not loaded"
        stops, matched_addr = find_stops_by_address(feed, address, radius_meters, max_stops)
        result = f"Matched address: {matched_addr}\n\nStops:\n"
        result += stops.to_string() if hasattr(stops, 'to_string') else str(stops)
        return result
    return find_stops_by_address_tool


def create_find_route(feed):
    """Create a function to find route with feed bound"""
    def find_route_tool(search_term: str, threshold: int = 80) -> str:
        """
        Find a route by searching through route IDs, short names, and long names.
        Args:
            search_term: Term to search for
            threshold: Matching threshold (default 80)
        Returns: Route information as string
        """
        if not feed:
            return "Error: GTFS feed not loaded"
        result = find_route(feed, search_term, threshold)
        if result is None:
            return "No route found"
        return result.to_string() if hasattr(result, 'to_string') else str(result)
    return find_route_tool


def get_geo_location_tool(geo_address: str) -> str:
    """
    Convert an address to geographic coordinates (latitude, longitude).
    Args:
        geo_address: Address string
    Returns: String with coordinates and formatted address
    """
    location, formatted_addr = get_geo_location(geo_address)
    if location:
        return f"Coordinates: {location[0]}, {location[1]}\nFormatted address: {formatted_addr}"
    return "Location not found"


def get_gtfs_tools(feed=None):
    """Get all GTFS tools as functions with feed bound"""
    tools = []
    
    if feed:
        tools.append(create_find_stops_by_full_name(feed))
        tools.append(create_find_stops_by_street(feed))
        tools.append(create_find_stops_by_intersection(feed))
        tools.append(create_find_stops_by_address(feed))
        tools.append(create_find_route(feed))
    
    # This one doesn't need feed
    tools.append(get_geo_location_tool)
    
    return tools
