from state import GraphState, narrative_sections
from typing import Dict, Any


def generate_section(state: GraphState, section_generator_chain) -> Dict[str, Any]:
    section = state["narrative_position"]
    print(f"Generating {section} section...")

    style_guide = state["style_guide"]
    summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    section_description = narrative_sections[section]
   
    section_text = state.get("current_section_draft", "There is no previous draft yet")
    feedback = state.get("draft_feedback", "None yet")

    section_draft_response = section_generator_chain.invoke({
        "style_guide": style_guide,
        "summary": summary,
        "previous_section_text": previous_section_text,
        "section": section,
        "section_description": section_description,
        "feedback": feedback
    })
    return {"current_section_draft": section_draft_response.section_draft}
