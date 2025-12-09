from narrative_engine.state import GraphState, narrative_section_mapping
from typing import Dict, Any


def transition_to_next_section(state: GraphState) -> Dict[str, Any]:
    """
    Transition from the current completed section to the next section.
    
    Stores the completed section in the polished sections dictionary, updates
    the narrative position to the next section, and resets state variables
    for the next section generation cycle.
    
    Args:
        state: Current graph state containing the completed section
        
    Returns:
        Dictionary containing updated narrative position, polished sections,
        and reset state variables for the next section
    """
    section = state["narrative_position"]
    print(f"Transitioning from {section} section")

    next_section = narrative_section_mapping.get(section, "__END__")

    polished_section = state["current_section_draft"]
    all_polished_sections = state.get("all_polished_sections", {})
    all_polished_sections[section] = polished_section

    return {
        "narrative_position": next_section,
        "all_polished_sections": all_polished_sections,
        "should_continue": True,
        "previous_section_text": polished_section,
        "current_section_draft": None,
        "draft_feedback": None,
        "revision_count": 0,
    }
