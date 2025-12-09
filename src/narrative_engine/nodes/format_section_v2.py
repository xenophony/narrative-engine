from narrative_engine.state import GraphState
from typing import Dict, Any


def format_section(state: GraphState, formatter_chain) -> Dict[str, Any]:
    """
    Apply final formatting to the polished section.
    
    Performs final text formatting, ensuring consistent markdown structure
    and presentation for the completed section.
    
    Args:
        state: Current graph state containing the polished section
        formatter_chain: LangChain chain for formatting section text
        
    Returns:
        Dictionary containing the formatted section
    """
    section = state["narrative_position"]
    print(f"Formatting {section} section")
    
    current_section_draft = state.get("current_section_draft", "None yet")
    
    formatted_response = formatter_chain.invoke({
        "text_section": current_section_draft
    })
    
    return {"current_section_draft": formatted_response}
