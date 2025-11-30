"""Prompt template generation"""
from app.core.gtfs_loader import GTFSLoader
from app.prompts.system_prompts import (
    BASE_PROMPT,
    GTFS_STRUCTURE,
    BASE_GTFS_FEED_DATATYPES,
    TASK_INSTRUCTION,
    TASK_INSTRUCTION_VIZ,
    TASK_TIPS,
    VISUALIZATION_TIPS,
)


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

