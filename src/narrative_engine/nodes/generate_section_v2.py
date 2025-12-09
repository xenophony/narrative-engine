from narrative_engine.state import GraphState, narrative_sections
from typing import Dict, Any


def generate_section(state: GraphState, section_generator_chain) -> Dict[str, Any]:
    """
    Generate a draft for the current narrative section.
    
    Uses the section generator chain to create a new section draft based on the
    current narrative position, style guide, previous context, and any feedback
    from previous revision attempts.
    
    Args:
        state: Current graph state containing narrative context
        section_generator_chain: LangChain chain for generating section content
        
    Returns:
        Dictionary containing the generated section draft
    """
    section = state["narrative_position"]
    feedback = state.get("draft_feedback", "None yet")
    if feedback == "None yet":
        print(f"Generating {section} section")
    else:
        print(f"Revising {section} section")

    style_guide = state["style_guide"]
    summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    
    narrative_outline = getattr(state["narrative_outline"], section)

    section_draft_response = section_generator_chain.invoke({
        "style_guide": style_guide,
        "summary": summary,
        "previous_section_text": previous_section_text,
        "section": section,
        "narrative_outline": narrative_outline,
        "feedback": feedback
    })
    
    return {"current_section_draft": section_draft_response.section_draft}
