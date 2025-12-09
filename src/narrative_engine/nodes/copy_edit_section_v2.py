from narrative_engine.state import GraphState
from typing import Dict, Any


def copy_edit_section(state: GraphState, copy_editor_chain) -> Dict[str, Any]:
    """
    Perform copy editing on the approved section draft.
    
    Applies final polish, grammar corrections, and style consistency improvements
    to the section. Stores both the original draft and polished version in state.
    
    Args:
        state: Current graph state containing the approved section draft
        copy_editor_chain: LangChain chain for copy editing section content
        
    Returns:
        Dictionary containing the polished section and updated all_sections dictionary
    """
    section = state["narrative_position"]
    print(f"Copy editing {section} section")

    style_guide = state["style_guide"]
    summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    section_draft = state.get("current_section_draft", "None yet")
    narrative_outline = getattr(state["narrative_outline"], section)
    feedback = state.get("draft_feedback", "None yet")
    
    edited_response = copy_editor_chain.invoke({
        "style_guide": style_guide,
        "summary": summary,
        "previous_section_text": previous_section_text,
        "section_draft": section_draft,
        "narrative_outline": narrative_outline,
        "feedback": feedback
    })

    polished_section = edited_response.edited_section
    all_sections = state.get("all_sections", {})
    all_sections[section] = section_draft
    
    return {"current_section_draft": polished_section, "all_sections": all_sections}
