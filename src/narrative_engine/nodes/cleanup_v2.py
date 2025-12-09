from typing import Any, Dict
from narrative_engine.state import GraphState, narrative_section_mapping 
from datetime import datetime
import json
import os


def final_cleanup_node(state: GraphState) -> Dict[str, Any]:
    """
    Assemble the final narrative text from all polished sections and save output files.
    
    Combines all completed sections in the correct narrative order, formats them
    with markdown headings, and saves both the final narrative text and the complete
    state for potential future reloading.
    
    Args:
        state: Final graph state containing all polished sections
        
    Returns:
        Dictionary containing the final narrative text and termination flag
    """
    print("Finalizing narrative assembly and saving state")
    
    polished_sections = state.get("all_polished_sections", {})
    
    # Determine the correct section order based on narrative structure
    section_keys_in_order = list(narrative_section_mapping.keys()) 
    final_text_parts = []
    
    # Assemble sections in order, adding markdown formatting
    for section_key in section_keys_in_order:
        if section_key in polished_sections:
            # Add markdown heading for section clarity
            final_text_parts.append(f"\n\n## {section_key.replace('_', ' ').title()}\n") 
            final_text_parts.append(polished_sections[section_key])
            final_text_parts.append("\n\n")
            
    final_narrative = "".join(final_text_parts)
    
    # Ensure output directories exist
    narratives_dir = "output/narratives"
    state_dir = "output/state"
    os.makedirs(narratives_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    
    # Save output files with timestamp
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save the final narrative text as markdown
    text_filename = os.path.join(narratives_dir, f"narrative_{timestamp_str}.md")
    try:
        with open(text_filename, "w", encoding="utf-8") as f:
            f.write(final_narrative)
        print(f"Narrative saved to: {text_filename}")
    except IOError as e:
        print(f"Error saving narrative file: {e}")

    # Save the full state for potential reloading
    state_filename = os.path.join(state_dir, f"state_review_{timestamp_str}.json")
    try:
        def serialize_state(obj):
            """Helper function to serialize Pydantic models to dictionaries."""
            if hasattr(obj, 'dict'):
                return obj.dict()
            return obj

        with open(state_filename, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=serialize_state)
        print(f"State saved to: {state_filename}")
    except Exception as e:
        print(f"Error saving state file: {e}")

    return {
        "final_narrative_text": final_narrative,
        "should_continue": False 
    }
