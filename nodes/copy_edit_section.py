from state import GraphState
from typing import Dict, Any


def copy_edit_section(state: GraphState, copy_editor_chain) -> Dict[str, Any]:
    section = state["narrative_position"]
    print(f"Copy editing {section} section...")

    style_guide = state["style_guide"]
    summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    section_draft = state.get("current_section_draft", "None yet")
    

    edited_response = copy_editor_chain.invoke({
        "style_guide": style_guide,
        "summary": summary,
        "previous_section_text": previous_section_text,
        "section_draft": section_draft
    })

    polished_section = edited_response.edited_section
    all_sections = state.get("all_sections", {})
    all_sections[section] = section_draft

    
    return {"current_section_draft": polished_section, "all_sections": all_sections}