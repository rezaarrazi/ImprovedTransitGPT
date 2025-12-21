"""GBFS tools for fetching and processing bikeshare data following GBFS specification (supports v2.3 and v3.0+)"""
import requests
import json
import os
import tempfile
from typing import Optional
from app.utils.constants import DEFAULT_GBFS_URL

# Temporary directory for GBFS data files
TEMP_GBFS_DIR = os.path.join(tempfile.gettempdir(), "gbfs_data")

def ensure_temp_dir():
    """Ensure temp directory exists and return its path"""
    os.makedirs(TEMP_GBFS_DIR, exist_ok=True)
    return TEMP_GBFS_DIR

def save_data_to_file(data: dict, filename: str) -> str:
    """Save data to JSON file in temp directory and return file path"""
    ensure_temp_dir()
    filepath = os.path.join(TEMP_GBFS_DIR, filename)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    return filepath


def get_gbfs_tools(gbfs_url: str = None):
    """Get all GBFS tools with URL bound"""
    if gbfs_url is None:
        gbfs_url = DEFAULT_GBFS_URL
    tools = []
    
    def create_get_station_info_tool():
        """Create a function to get station information with URL bound"""
        def get_station_info(station_id: Optional[str] = None) -> str:
            """
            Get information about bike stations from GBFS feed and save to file.
            Args:
                station_id: Optional station ID. If not provided, returns all stations.
            Returns: Path to saved JSON file
            """
            try:
                # Get GBFS discovery file (gbfs.json)
                # According to GBFS spec, discovery file structure: {"data": {"<language>": {"feeds": [...]}}}
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                # Find station_information endpoint
                # Try "en" first, then any available language
                station_info_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "station_information":
                            station_info_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not station_info_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "station_information":
                                station_info_url = feed.get("url")
                                break
                        if station_info_url:
                            break
                
                if not station_info_url:
                    return "Error: station_information feed not found"
                
                # Fetch station information
                response = requests.get(station_info_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                stations = data.get("data", {}).get("stations", [])
                
                # Prepare data to save
                if station_id:
                    # Filter by station ID
                    station = next((s for s in stations if s.get("station_id") == station_id), None)
                    if station:
                        save_data = {"station": station, "metadata": data.get("last_updated"), "ttl": data.get("ttl")}
                    else:
                        return f"Error: Station {station_id} not found"
                else:
                    save_data = data  # Save full response
                
                # Save to file
                filename = f"station_info_{station_id or 'all'}.json"
                filepath = save_data_to_file(save_data, filename)
                return f"Station information saved to: {filepath}"
                    
            except Exception as e:
                return f"Error fetching station info: {str(e)}"
        
        return get_station_info
    
    def create_get_station_status_tool():
        """Create a function to get real-time station status with URL bound"""
        def get_station_status(station_id: Optional[str] = None) -> str:
            """
            Get real-time status of bike stations (available bikes, docks, etc.) and save to file.
            Args:
                station_id: Optional station ID. If not provided, returns all stations.
            Returns: Path to saved JSON file
            """
            try:
                # Get GBFS discovery file (gbfs.json)
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                # Find station_status endpoint
                station_status_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "station_status":
                            station_status_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not station_status_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "station_status":
                                station_status_url = feed.get("url")
                                break
                        if station_status_url:
                            break
                
                if not station_status_url:
                    return "Error: station_status feed not found"
                
                # Fetch station status
                response = requests.get(station_status_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                stations = data.get("data", {}).get("stations", [])
                
                # Prepare data to save
                if station_id:
                    station = next((s for s in stations if s.get("station_id") == station_id), None)
                    if station:
                        save_data = {"station": station, "metadata": data.get("last_updated"), "ttl": data.get("ttl")}
                    else:
                        return f"Error: Station {station_id} not found"
                else:
                    save_data = data  # Save full response
                
                # Save to file
                filename = f"station_status_{station_id or 'all'}.json"
                filepath = save_data_to_file(save_data, filename)
                return f"Station status saved to: {filepath}"
                    
            except Exception as e:
                return f"Error fetching station status: {str(e)}"
        
        return get_station_status
    
    def create_get_vehicle_status_tool():
        """Create a function to get vehicle status with URL bound (supports both v2.3 free_bike_status and v3.0+ vehicle_status)"""
        def get_vehicle_status(vehicle_id: Optional[str] = None) -> str:
            """
            Get status of vehicles (free-floating or dockless vehicles).
            Automatically handles both GBFS v2.3 (free_bike_status.json) and v3.0+ (vehicle_status.json) formats.
            Args:
                vehicle_id: Optional vehicle ID (or bike_id for v2.3). If not provided, returns all vehicles.
            Returns: JSON string with vehicle information
            """
            try:
                # Get GBFS discovery file (gbfs.json)
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                # Find vehicle_status endpoint (v3.0+ name, formerly free_bike_status)
                vehicle_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "vehicle_status":
                            vehicle_url = feed.get("url")
                            break
                        # Fallback to old name for backward compatibility
                        if feed.get("name") == "free_bike_status":
                            vehicle_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not vehicle_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "vehicle_status":
                                vehicle_url = feed.get("url")
                                break
                            if feed.get("name") == "free_bike_status":
                                vehicle_url = feed.get("url")
                                break
                        if vehicle_url:
                            break
                
                if not vehicle_url:
                    return "Error: vehicle_status feed not found or not available"
                
                # Fetch vehicle status
                response = requests.get(vehicle_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                # Handle both v3.0+ format (vehicles) and legacy format (bikes)
                data_obj = data.get("data", {})
                vehicles = data_obj.get("vehicles", data_obj.get("bikes", []))
                
                # Prepare data to save
                if vehicle_id:
                    vehicle = None
                    for v in vehicles:
                        if v.get("vehicle_id") == vehicle_id or v.get("bike_id") == vehicle_id:
                            vehicle = v
                            break
                    if vehicle:
                        save_data = {"vehicle": vehicle, "metadata": data.get("last_updated"), "ttl": data.get("ttl")}
                    else:
                        return f"Error: Vehicle {vehicle_id} not found"
                else:
                    save_data = data  # Save full response
                
                # Save to file
                filename = f"vehicle_status_{vehicle_id or 'all'}.json"
                filepath = save_data_to_file(save_data, filename)
                return f"Vehicle status saved to: {filepath}"
                    
            except Exception as e:
                return f"Error fetching vehicle status: {str(e)}"
        
        return get_vehicle_status
    
    def create_get_system_info_tool():
        """Create a function to get system information with URL bound"""
        def get_system_info() -> str:
            """
            Get general system information (name, operator, etc.) and save to file.
            Returns: Path to saved JSON file
            """
            try:
                # Get GBFS discovery file (gbfs.json)
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                # Find system_information endpoint (REQUIRED by GBFS spec)
                system_info_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_information":
                            system_info_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not system_info_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_information":
                                system_info_url = feed.get("url")
                                break
                        if system_info_url:
                            break
                
                if not system_info_url:
                    return "Error: system_information feed not found"
                
                # Fetch system information
                response = requests.get(system_info_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                # Save to file
                filename = "system_info.json"
                filepath = save_data_to_file(data, filename)
                return f"System information saved to: {filepath}"
                    
            except Exception as e:
                return f"Error fetching system info: {str(e)}"
        
        return get_system_info
    
    def create_find_stations_nearby_tool():
        """Create a function to find stations near a location with URL bound"""
        def find_stations_nearby(latitude: float, longitude: float, radius_meters: float = 500) -> str:
            """
            Find bike stations near a given location.
            Args:
                latitude: Latitude of the location
                longitude: Longitude of the location
                radius_meters: Search radius in meters (default 500)
            Returns: JSON string with nearby stations
            """
            try:
                import math
                
                # Get station information
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                station_info_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "station_information":
                            station_info_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not station_info_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "station_information":
                                station_info_url = feed.get("url")
                                break
                        if station_info_url:
                            break
                
                if not station_info_url:
                    return "Error: station_information feed not found"
                
                response = requests.get(station_info_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                stations = data.get("data", {}).get("stations", [])
                
                # Calculate distance for each station
                nearby_stations = []
                for station in stations:
                    station_lat = station.get("lat")
                    station_lon = station.get("lon")
                    
                    if station_lat and station_lon:
                        # Haversine formula for distance
                        R = 6371000  # Earth radius in meters
                        dlat = math.radians(station_lat - latitude)
                        dlon = math.radians(station_lon - longitude)
                        a = (math.sin(dlat/2)**2 + 
                             math.cos(math.radians(latitude)) * 
                             math.cos(math.radians(station_lat)) * 
                             math.sin(dlon/2)**2)
                        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                        distance = R * c
                        
                        if distance <= radius_meters:
                            station_copy = station.copy()
                            station_copy["distance_meters"] = round(distance, 2)
                            nearby_stations.append(station_copy)
                
                # Sort by distance
                nearby_stations.sort(key=lambda x: x.get("distance_meters", float('inf')))
                
                # Save to file
                save_data = {
                    "nearby_stations": nearby_stations,
                    "count": len(nearby_stations),
                    "search_location": {"lat": latitude, "lon": longitude},
                    "radius_meters": radius_meters
                }
                filename = f"nearby_stations_{latitude}_{longitude}_{radius_meters}.json"
                filepath = save_data_to_file(save_data, filename)
                return f"Nearby stations saved to: {filepath}"
                    
            except Exception as e:
                return f"Error finding nearby stations: {str(e)}"
        
        return find_stations_nearby
    
    def create_get_vehicle_types_tool():
        """Create a function to get vehicle types with URL bound (GBFS v2.1+)"""
        def get_vehicle_types(vehicle_type_id: Optional[str] = None) -> str:
            """
            Get vehicle types available in the system.
            According to GBFS v2.1+, this is conditionally REQUIRED for systems with vehicle type information.
            Args:
                vehicle_type_id: Optional vehicle type ID. If not provided, returns all vehicle types.
            Returns: JSON string with vehicle type information
            """
            try:
                # Get GBFS discovery file
                discovery = requests.get(gbfs_url, timeout=10).json()
                
                vehicle_types_url = None
                data_obj = discovery.get("data", {})
                
                # Try English first
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "vehicle_types":
                            vehicle_types_url = feed.get("url")
                            break
                
                # If not found, try any language
                if not vehicle_types_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "vehicle_types":
                                vehicle_types_url = feed.get("url")
                                break
                        if vehicle_types_url:
                            break
                
                if not vehicle_types_url:
                    return "Error: vehicle_types feed not found or not available"
                
                # Fetch vehicle types
                response = requests.get(vehicle_types_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                vehicle_types = data.get("data", {}).get("vehicle_types", [])
                
                if vehicle_type_id:
                    # Filter by vehicle type ID
                    vehicle_type = next((vt for vt in vehicle_types if vt.get("vehicle_type_id") == vehicle_type_id), None)
                    if vehicle_type:
                        return json.dumps(vehicle_type, indent=2)
                    else:
                        return f"Vehicle type {vehicle_type_id} not found"
                else:
                    return json.dumps({"vehicle_types": vehicle_types, "count": len(vehicle_types)}, indent=2)
                    
            except Exception as e:
                return f"Error fetching vehicle types: {str(e)}"
        
        return get_vehicle_types
    
    def create_get_system_hours_tool():
        """Create a function to get system hours with URL bound (v2.3 only)"""
        def get_system_hours() -> str:
            """
            Get system hours of operation.
            Note: This is only available in GBFS v2.3. In v3.0+, this information is in system_information.opening_hours.
            Returns: JSON string with system hours
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                system_hours_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_hours":
                            system_hours_url = feed.get("url")
                            break
                
                if not system_hours_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_hours":
                                system_hours_url = feed.get("url")
                                break
                        if system_hours_url:
                            break
                
                if not system_hours_url:
                    return "Error: system_hours feed not found or not available (may not be available in v3.0+)"
                
                response = requests.get(system_hours_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                return json.dumps(data.get("data", {}), indent=2)
            except Exception as e:
                return f"Error fetching system hours: {str(e)}"
        
        return get_system_hours
    
    def create_get_system_calendar_tool():
        """Create a function to get system calendar with URL bound (v2.3 only)"""
        def get_system_calendar() -> str:
            """
            Get system calendar/dates of operation.
            Note: This is only available in GBFS v2.3. In v3.0+, this information is in system_information.opening_hours.
            Returns: JSON string with system calendar
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                system_calendar_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_calendar":
                            system_calendar_url = feed.get("url")
                            break
                
                if not system_calendar_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_calendar":
                                system_calendar_url = feed.get("url")
                                break
                        if system_calendar_url:
                            break
                
                if not system_calendar_url:
                    return "Error: system_calendar feed not found or not available (may not be available in v3.0+)"
                
                response = requests.get(system_calendar_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                return json.dumps(data.get("data", {}), indent=2)
            except Exception as e:
                return f"Error fetching system calendar: {str(e)}"
        
        return get_system_calendar
    
    def create_get_system_regions_tool():
        """Create a function to get system regions with URL bound"""
        def get_system_regions(region_id: Optional[str] = None) -> str:
            """
            Get system regions information.
            Args:
                region_id: Optional region ID. If not provided, returns all regions.
            Returns: JSON string with region information
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                system_regions_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_regions":
                            system_regions_url = feed.get("url")
                            break
                
                if not system_regions_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_regions":
                                system_regions_url = feed.get("url")
                                break
                        if system_regions_url:
                            break
                
                if not system_regions_url:
                    return "Error: system_regions feed not found or not available"
                
                response = requests.get(system_regions_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                regions = data.get("data", {}).get("regions", [])
                
                if region_id:
                    region = next((r for r in regions if r.get("region_id") == region_id), None)
                    if region:
                        return json.dumps(region, indent=2)
                    else:
                        return f"Region {region_id} not found"
                else:
                    return json.dumps({"regions": regions, "count": len(regions)}, indent=2)
            except Exception as e:
                return f"Error fetching system regions: {str(e)}"
        
        return get_system_regions
    
    def create_get_system_pricing_plans_tool():
        """Create a function to get system pricing plans with URL bound"""
        def get_system_pricing_plans(plan_id: Optional[str] = None) -> str:
            """
            Get system pricing plans information.
            Args:
                plan_id: Optional plan ID. If not provided, returns all pricing plans.
            Returns: JSON string with pricing plan information
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                pricing_plans_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_pricing_plans":
                            pricing_plans_url = feed.get("url")
                            break
                
                if not pricing_plans_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_pricing_plans":
                                pricing_plans_url = feed.get("url")
                                break
                        if pricing_plans_url:
                            break
                
                if not pricing_plans_url:
                    return "Error: system_pricing_plans feed not found or not available"
                
                response = requests.get(pricing_plans_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                plans = data.get("data", {}).get("plans", [])
                
                if plan_id:
                    plan = next((p for p in plans if p.get("plan_id") == plan_id), None)
                    if plan:
                        return json.dumps(plan, indent=2)
                    else:
                        return f"Pricing plan {plan_id} not found"
                else:
                    return json.dumps({"plans": plans, "count": len(plans)}, indent=2)
            except Exception as e:
                return f"Error fetching pricing plans: {str(e)}"
        
        return get_system_pricing_plans
    
    def create_get_system_alerts_tool():
        """Create a function to get system alerts with URL bound"""
        def get_system_alerts(alert_id: Optional[str] = None) -> str:
            """
            Get current system alerts and notices.
            Args:
                alert_id: Optional alert ID. If not provided, returns all active alerts.
            Returns: JSON string with alert information
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                system_alerts_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "system_alerts":
                            system_alerts_url = feed.get("url")
                            break
                
                if not system_alerts_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "system_alerts":
                                system_alerts_url = feed.get("url")
                                break
                        if system_alerts_url:
                            break
                
                if not system_alerts_url:
                    return "Error: system_alerts feed not found or not available"
                
                response = requests.get(system_alerts_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                alerts = data.get("data", {}).get("alerts", [])
                
                if alert_id:
                    alert = next((a for a in alerts if a.get("alert_id") == alert_id), None)
                    if alert:
                        return json.dumps(alert, indent=2)
                    else:
                        return f"Alert {alert_id} not found"
                else:
                    return json.dumps({"alerts": alerts, "count": len(alerts)}, indent=2)
            except Exception as e:
                return f"Error fetching system alerts: {str(e)}"
        
        return get_system_alerts
    
    def create_get_gbfs_versions_tool():
        """Create a function to get GBFS versions with URL bound"""
        def get_gbfs_versions() -> str:
            """
            Get available GBFS versions for this system.
            Returns: JSON string with version information
            """
            try:
                discovery = requests.get(gbfs_url, timeout=10).json()
                gbfs_versions_url = None
                data_obj = discovery.get("data", {})
                
                if "en" in data_obj:
                    for feed in data_obj["en"].get("feeds", []):
                        if feed.get("name") == "gbfs_versions":
                            gbfs_versions_url = feed.get("url")
                            break
                
                if not gbfs_versions_url:
                    for lang_code in data_obj.keys():
                        for feed in data_obj[lang_code].get("feeds", []):
                            if feed.get("name") == "gbfs_versions":
                                gbfs_versions_url = feed.get("url")
                                break
                        if gbfs_versions_url:
                            break
                
                if not gbfs_versions_url:
                    return "Error: gbfs_versions feed not found or not available"
                
                response = requests.get(gbfs_versions_url, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                return json.dumps(data.get("data", {}), indent=2)
            except Exception as e:
                return f"Error fetching GBFS versions: {str(e)}"
        
        return get_gbfs_versions
    
    # Add all tools
    tools.append(create_get_station_info_tool())
    tools.append(create_get_station_status_tool())
    tools.append(create_get_vehicle_status_tool())
    tools.append(create_get_system_info_tool())
    tools.append(create_get_vehicle_types_tool())
    tools.append(create_get_system_hours_tool())
    tools.append(create_get_system_calendar_tool())
    tools.append(create_get_system_regions_tool())
    tools.append(create_get_system_pricing_plans_tool())
    tools.append(create_get_system_alerts_tool())
    tools.append(create_get_gbfs_versions_tool())
    tools.append(create_find_stations_nearby_tool())
    
    return tools

