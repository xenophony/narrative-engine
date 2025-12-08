from state import GraphState, narrative_section_mapping
from typing import Dict, Any


def review_section(state: GraphState, section_review_chain) -> Dict[str, Any]:
    section = state["narrative_position"]
    print(f"Reviewing {section} section...")

    style_guide = state["style_guide"]
    summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    section_draft = state.get("current_section_draft", "None yet")
    feedback = state.get("draft_feedback", "None yet")
    next_section = narrative_section_mapping[section]
    revision_count = state.get("revision_count", 0)


    section_review = section_review_chain.invoke({
        "style_guide": style_guide,
        "summary": summary,
        "previous_section_text": previous_section_text,
        "section_draft": section_draft,
        "feedback": feedback,
        "next_section": next_section,
        "section": section
    })

    if section_review.should_continue:
        new_revision_count = 0
    else:
        new_revision_count = revision_count + 1
    return {
        "draft_feedback": section_review.feedback, 
        "should_continue": section_review.should_continue,
        "revision_count": new_revision_count
        }