from narrative_engine.state import GraphState
from typing import Dict, Any


def summarize_story(state: GraphState, summary_chain) -> Dict[str, Any]:
    """
    Update the narrative summary with the most recently completed section.
    
    Creates or updates a running summary of the narrative that includes all
    completed sections. This summary is used to provide context for subsequent
    section generation.
    
    Args:
        state: Current graph state containing the completed section and previous summary
        summary_chain: LangChain chain for generating narrative summaries
        
    Returns:
        Dictionary containing the updated summary
    """
    print("Summarizing story")
    
    summary = state.get("summary", "None yet")
    style_guide = state["style_guide"]
    previous_summary = state.get("summary", "None yet")
    previous_section_text = state.get("previous_section_text", "None yet")
    narrative_outline = getattr(state["narrative_outline"], state["narrative_position"])
    
    summary_response = summary_chain.invoke({
        "style_guide": style_guide,
        "summary": previous_summary,
        "previous_section_text": previous_section_text,
        "narrative_outline": narrative_outline
    })

    new_summary = summary_response.summary
    return {"summary": new_summary}
