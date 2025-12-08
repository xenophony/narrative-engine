from state import GraphState
from typing import Dict, Any


def summarize_story(state: GraphState, summary_chain) -> Dict[str, Any]:
    
    print(f"Summarizing story...")
    summary = state.get("summary", "None yet")
    style_guide = state["style_guide"]
    previous_summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")

    summary_response = summary_chain.invoke({
        "style_guide": style_guide,
        "summary": previous_summary,
        "previous_section_text": previous_section_text
    })

    new_summary = summary_response.summary
    return {"summary": new_summary}