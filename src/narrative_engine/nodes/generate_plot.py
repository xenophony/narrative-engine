from narrative_engine.state import GraphState, narrative_sections
from typing import Dict, Any


def generate_plot(state: GraphState, plot_generator_chain) -> Dict[str, Any]:
    """
    Generate a detailed plot outline for the entire narrative.
    
    Creates a structured narrative outline that defines the content and direction
    for each section of the story based on the style guide and narrative structure.
    
    Args:
        state: Graph state containing the style guide
        plot_generator_chain: LangChain chain for generating plot outlines
        
    Returns:
        Dictionary containing the generated narrative outline
    """
    print("Generating plot outline")

    style_guide = state["style_guide"]

    plot_generator_response = plot_generator_chain.invoke({
        "style_guide": style_guide,
        "PLOT_SECTION_DEFINITIONS": narrative_sections
    })
    
    return {"narrative_outline": plot_generator_response}
