"""Stop finding utilities for GTFS feeds"""
import re
import os
import pandas as pd
from thefuzz import fuzz, process
from geopy.distance import geodesic
from geopy.geocoders import Nominatim
import googlemaps


def remove_text_in_braces(text):
    """Remove text in braces and any extra spaces"""
    return re.sub(r"\s*\(.*?\)\s*", " ", text).strip()


def get_geo_location(geo_address):
    """
    Retrieve geographical coordinates and formatted address for a given location.
    
    Uses Google Maps API if available, otherwise falls back to Nominatim.
    """
    gmap_api_key = os.getenv("GMAP_API")
    
    if gmap_api_key:
        try:
            gmaps = googlemaps.Client(key=gmap_api_key)
            location = gmaps.geocode(geo_address)
            if location:
                geometry = location[0]["geometry"]["location"]
                formatted_address = location[0]["formatted_address"]
                return (geometry["lat"], geometry["lng"]), formatted_address
        except Exception:
            pass
    
    # Fallback to Nominatim
    geolocator = Nominatim(user_agent="transitgpt")
    location = geolocator.geocode(geo_address)
    if location:
        return (location.latitude, location.longitude), location.address
    else:
        return None, None


def fuzzy_match(string: str, pattern: str, threshold: int = 80) -> bool:
    """Perform a fuzzy string match using partial ratio comparison"""
    return fuzz.partial_ratio(string.lower(), pattern.lower()) >= threshold


def find_stops_by_full_name(feed, name: str, threshold: int = 80) -> pd.DataFrame:
    """Find stops by fuzzy matching their full names"""
    stops_df = feed.stops.copy()
    stops_df["stop_name_cleaned"] = stops_df["stop_name"].apply(remove_text_in_braces)

    stops_df["match_score_original"] = stops_df["stop_name"].apply(
        lambda x: fuzz.partial_ratio(x.lower(), name.lower())
    )
    stops_df["match_score_cleaned"] = stops_df["stop_name_cleaned"].apply(
        lambda x: fuzz.partial_ratio(x.lower(), name.lower())
    )

    stops_df["match_score"] = stops_df[
        ["match_score_original", "match_score_cleaned"]
    ].max(axis=1)

    matching_stops = stops_df[stops_df["match_score"] >= threshold]
    matching_stops = matching_stops.sort_values("match_score", ascending=False)
    best_match = matching_stops["match_score"].max() if not matching_stops.empty else 0
    best_matches = matching_stops[matching_stops["match_score"] == best_match]
    best_matches = best_matches.drop(
        columns=["stop_name_cleaned", "match_score_original", "match_score_cleaned"]
    )

    return best_matches


def find_stops_by_street(feed, street_root: str, threshold: int = 80) -> pd.DataFrame:
    """Find stops by fuzzy matching a street name"""
    street_root = street_root.lower()
    stops_df = feed.stops.copy()
    stops_df["stop_name_cleaned"] = stops_df["stop_name"].apply(remove_text_in_braces)
    stops_df["match_score"] = stops_df["stop_name_cleaned"].apply(
        lambda x: fuzz.token_set_ratio(x, street_root)
    )

    matching_stops = stops_df[stops_df["match_score"] >= threshold]
    matching_stops = matching_stops.sort_values("match_score", ascending=False)
    highest_score = (
        matching_stops["match_score"].max() if not matching_stops.empty else 0
    )
    best_matches = matching_stops[matching_stops["match_score"] == highest_score]
    best_matches.drop(columns=["stop_name_cleaned"], inplace=True)
    return best_matches


def find_stops_by_intersection(
    feed, street1_root: str, street2_root: str, threshold: int = 80
) -> pd.DataFrame:
    """Find stops by fuzzy matching two intersecting street names"""
    return feed.stops[
        feed.stops["stop_name"].apply(lambda x: fuzzy_match(x, street1_root, threshold))
        & feed.stops["stop_name"].apply(
            lambda x: fuzzy_match(x, street2_root, threshold)
        )
    ]


def find_nearby_stops(
    lat: float,
    lon: float,
    stops_df: pd.DataFrame,
    max_distance: float = 200,
    max_stops: int = 5,
) -> pd.DataFrame:
    """Find stops within a specified distance of a given location"""
    stops_df = stops_df.copy()
    stops_df["distance"] = stops_df.apply(
        lambda row: geodesic((lat, lon), (row["stop_lat"], row["stop_lon"])).meters,
        axis=1,
    )
    stops_within_threshold = stops_df[stops_df["distance"] <= max_distance].sort_values(
        "distance"
    )
    if not stops_within_threshold.empty:
        return stops_within_threshold
    else:
        return stops_df.nsmallest(max_stops, "distance")


def find_stops_by_address(
    feed, address: str, radius_meters: float = 200, max_stops: int = 5
) -> tuple:
    """Find stops near a specified address within a defined radius"""
    location, matched_address = get_geo_location(address)

    if not location:
        return pd.DataFrame(), None

    lat, lon = location
    matched_stops = find_nearby_stops(lat, lon, feed.stops, radius_meters, max_stops)

    return matched_stops, matched_address


def find_route(feed, search_term, threshold=80):
    """Find a route by searching through route IDs, short names, and long names"""
    route_fields = ["route_id", "route_short_name", "route_long_name"]

    # Create a long Series with all fields
    long_series = pd.concat([feed.routes[field].astype(str) for field in route_fields])

    # Perform the fuzzy matching on the long series
    match = process.extractOne(search_term, long_series, scorer=fuzz.ratio)

    if match[1] >= threshold:
        route_row = feed.routes.iloc[match[2]]
        return route_row
    else:
        return None

