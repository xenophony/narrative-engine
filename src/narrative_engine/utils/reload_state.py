import os
import glob
from pathlib import Path
import json

from narrative_engine.state import GraphState
from narrative_engine.chains.plot_generator import NarrativeOutline

def reload_state():
    """
    Reload the narrative generation state from the most recent saved state file.
    
    Searches for state files in the output/state directory and loads the most recent one.
    Also checks the legacy restart directory for backward compatibility.
    Handles conversion of serialized NarrativeOutline objects back to Pydantic models.
    
    Returns:
        GraphState object if successful, None if no state files found or if loading fails
    """
    # Check new output directory first, then legacy restart directory for backward compatibility
    state_dir = "output/state"
    legacy_dir = "restart"
    
    search_paths = [
        os.path.join(state_dir, "state_review*.json"),
        os.path.join(legacy_dir, "state_review*.json")
    ]
    
    files = []
    for search_path in search_paths:
        found_files = glob.glob(search_path)
        if found_files:
            files.extend(found_files)
            print(f"Found state files in: {search_path}")
    
    if not files:
        print(f"No state files found in {state_dir} or {legacy_dir}")
        return None
    
    if not files:
        print("No state files found")
        return None

    latest_file_path = max(files)
    print(f"Loading state from: {latest_file_path}")
    
    try:
        with open(latest_file_path, "r", encoding="utf-8") as f:
            state_data = json.load(f)
            
            # Convert dictionary representation back to Pydantic NarrativeOutline object
            if state_data.get("narrative_outline") and isinstance(state_data["narrative_outline"], dict):
                try:
                    state_data["narrative_outline"] = NarrativeOutline(**state_data["narrative_outline"])
                except Exception as e:
                    print(f"Error: Failed to reconstruct NarrativeOutline from dictionary")
                    print(f"Details: {e}")
                    raise
            
            restart_state = GraphState(**state_data)
            print("State loaded successfully")
            return restart_state
            
    except Exception as e:
        print(f"\nError loading state file: {latest_file_path}")
        print(f"Error details: {e}")
        return None
