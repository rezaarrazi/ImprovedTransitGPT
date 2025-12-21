"""Prompt template generation"""
from app.core.gtfs_loader import GTFSLoader
from app.prompts.system_prompts import (
    BASE_PROMPT,
    BASE_GBFS_PROMPT,
    GTFS_STRUCTURE,
    BASE_GTFS_FEED_DATATYPES,
    TASK_INSTRUCTION,
    TASK_INSTRUCTION_VIZ,
    GBFS_TASK_INSTRUCTION,
    TASK_TIPS,
    VISUALIZATION_TIPS,
)
from app.utils.constants import DEFAULT_GBFS_URL


def generate_system_prompt(loader: GTFSLoader, allow_viz: bool = False) -> str:
    """Generate system prompt for a GTFS feed"""
    distance_unit = loader.distance_unit
    distance_mapping = {"m": "Meters", "km": "Kilometers", "ft": "Feet", "mi": "Miles"}
    distance_unit_display = distance_mapping.get(distance_unit, distance_unit)
    
    # Generate file info and data types
    file_info = "\n\n## Sample from the feed:\nThe following is a sample from the feed, showcasing the first three lines from each file:\n\n"
    gtfs_feed_datatypes = BASE_GTFS_FEED_DATATYPES.format(distance_unit=distance_unit_display)
    
    feed = loader.feed
    file_list = loader.file_list
    
    for file_name in file_list:
        try:
            file = file_name.split(".txt")[0]
            if hasattr(feed, file):
                df = getattr(feed, file)
                df_string = df.head(3).to_markdown(index=False)
                
                file_info += f"### {file_name} (feed.{file})\n<feed-sample>\n"
                file_info += df_string + "\n</feed-sample>\n\n"
        except Exception as e:
            print(f"Failed to generate prompt for {file_name}: {e}")
            continue
    
    # Choose task instruction
    task_instruction = TASK_INSTRUCTION_VIZ if allow_viz else TASK_INSTRUCTION
    
    # Build final prompt
    final_prompt = (
        BASE_PROMPT
        + GTFS_STRUCTURE
        + gtfs_feed_datatypes
        + file_info
        + task_instruction
        + TASK_TIPS
    )
    
    # Add visualization tips if needed
    if allow_viz:
        final_prompt += VISUALIZATION_TIPS
    
    return final_prompt


def generate_gbfs_system_prompt(allow_viz: bool = False, gbfs_url: str = None) -> str:
    """Generate system prompt for GBFS bikeshare data"""
    if gbfs_url is None:
        gbfs_url = DEFAULT_GBFS_URL
    
    # Choose task instruction
    task_instruction = GBFS_TASK_INSTRUCTION
    
    # Build GBFS structure info - supports multiple GBFS versions
    gbfs_structure = """
## GBFS Structure
<gbfs-structure>

- GBFS (General Bikeshare Feed Specification) is a real-time data format for bikeshare systems
- Supports multiple GBFS versions (v2.3, v3.0, v3.1-RC2, etc.)
- Data is accessed via HTTP requests to GBFS endpoints
- The main discovery file (gbfs.json) is at: {gbfs_url}
- Discovery file structure: {{"data": {{"<language_code>": {{"feeds": [{{"name": "...", "url": "..."}}]}}}}}}
- Common endpoints (from discovery file):
  - system_information: System metadata (name, operator, timezone, etc.) - REQUIRED
  - station_information: Static station data (name, location, capacity) - Conditionally REQUIRED for docked systems
  - station_status: Real-time station status (available bikes, docks, is_renting, is_returning) - Conditionally REQUIRED for docked systems
  - vehicle_status (v3.0+) or free_bike_status (v2.3): Vehicle status for free-floating/dockless vehicles - Conditionally REQUIRED
  - vehicle_types: Vehicle type definitions (bike, scooter, etc.) - Conditionally REQUIRED if vehicle types are used (v2.1+)
  - system_hours: System hours of operation - OPTIONAL (v2.3 only, removed in v3.0+)
  - system_calendar: System calendar/dates - OPTIONAL (v2.3 only, removed in v3.0+)
  - vehicle_availability: Future vehicle availability for reservations - OPTIONAL (v3.1-RC2+)
  - system_regions: System regions - OPTIONAL
  - system_pricing_plans: Pricing information - OPTIONAL
  - system_alerts: System alerts and notices - OPTIONAL
  - geofencing_zones: Geofencing zones and rules - OPTIONAL (v2.1+)

- All GBFS responses follow this structure:
  {{"last_updated": <timestamp>, "ttl": <seconds>, "version": "<version>", "data": {{...}}}}

- Common field names:
  - station_id: Unique identifier for stations
  - vehicle_id (v3.0+) or bike_id (v2.3): Unique identifier for vehicles
  - lat, lon: Latitude and longitude coordinates
  - num_bikes_available: Number of available bikes at a station
  - num_docks_available: Number of available docks at a station
  - is_renting: Whether bikes can be rented from the station
  - is_returning: Whether bikes can be returned to the station

- Version differences:
  - v2.3: Uses free_bike_status.json, includes system_hours.json and system_calendar.json
  - v3.0+: Uses vehicle_status.json, system_hours/calendar moved to system_information.opening_hours

You can use the provided GBFS tools or make direct HTTP requests using the `requests` library.
All responses are in JSON format. The tools automatically handle version differences.

</gbfs-structure>
""".format(gbfs_url=gbfs_url)
    
    # Build final prompt
    final_prompt = (
        BASE_GBFS_PROMPT
        + gbfs_structure
        + task_instruction
        + TASK_TIPS
    )
    
    # Add visualization tips if needed
    if allow_viz:
        final_prompt += VISUALIZATION_TIPS
    
    return final_prompt

