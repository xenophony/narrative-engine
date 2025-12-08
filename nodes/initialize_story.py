from typing import Any, Dict

from state import GraphState
from langchain_core.messages import HumanMessage


def initialize_story(state: GraphState, initializer_chain) -> Dict[str, Any]:
    print("Initializing story...")
    specs = state["human_specification"]

    initialized_story = initializer_chain.invoke({"messages": [HumanMessage(content=specs)]})
    return {"style_guide": initialized_story.style_guide, "narrative_position": "EXPOSITION"}