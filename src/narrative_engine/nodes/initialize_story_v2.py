from typing import Any, Dict

from narrative_engine.state import GraphState
from langchain_core.messages import HumanMessage


def initialize_story(state: GraphState, initializer_chain) -> Dict[str, Any]:
    """
    Initialize a new narrative story from the human specification.
    
    Processes the initial story specification and generates a style guide
    that will be used throughout the narrative generation process. Sets the
    narrative position to the beginning (EXPOSITION).
    
    Args:
        state: Graph state containing the human specification
        initializer_chain: LangChain chain for initializing story style guide
        
    Returns:
        Dictionary containing the generated style guide and initial narrative position
    """
    print("Initializing story")
    specs = state["human_specification"]

    initialized_story = initializer_chain.invoke({"messages": [HumanMessage(content=specs)]})
    return {"style_guide": initialized_story, "narrative_position": "EXPOSITION"}
