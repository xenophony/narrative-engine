from typing import Any, Dict
from state import GraphState, narrative_section_mapping # Import the mapping for ordering

def final_cleanup_node(state: GraphState) -> Dict[str, Any]:
    """
    Assembles the final narrative text from all polished sections and logs critical failure.
    
    This node runs before END, providing the final output for the user.
    """
    
    print("--- Finalizing Narrative Assembly ---")
    
    polished_sections = state.get("all_polished_sections", {})
    
    # 1. Determine the correct section order (based on the mapping keys)
    # This assumes the order of keys in the mapping is the correct narrative sequence
    section_keys_in_order = list(narrative_section_mapping.keys()) 
    
    final_text_parts = []
    
    # 2. Iterate through the polished sections in the defined order
    for section_key in section_keys_in_order:
        if section_key in polished_sections:
            # Add a clear separator for readability between sections
            final_text_parts.append(f"\n\n--- {section_key} ---\n")
            final_text_parts.append(polished_sections[section_key])
            
    # 3. Concatenate all parts into a single string
    final_narrative = "".join(final_text_parts)
    
    # 4. Return the new final text to the state
    return {
        "final_narrative_text": final_narrative,
        # Keep the should_continue/final status for proper termination logging
        "should_continue": False 
    }