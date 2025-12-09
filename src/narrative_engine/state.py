from typing import Annotated, TypedDict, List, Dict
from langgraph.graph.message import add_messages
from narrative_engine.chains.plot_generator import NarrativeOutline


class GraphState(TypedDict):
    """
    State container for the narrative generation graph.
    
    Maintains all state information required for the narrative generation process,
    including the current section being worked on, revision tracking, style guidelines,
    and accumulated narrative content.
    """
    revision_count: int
    human_specification: str
    messages: Annotated[list, add_messages]
    style_guide: str
    previous_section_text: str
    all_sections: Dict[str, str]
    all_polished_sections: Dict[str, str]
    summary: str
    narrative_position: str
    current_section_draft: str
    draft_feedback: str
    should_continue: bool
    narrative_outline: NarrativeOutline
    final_narrative_text: str


# Dictionary mapping narrative section names to their descriptions
narrative_sections = {
    "EXPOSITION": "The segment of the narrative responsible for providing the necessary background information. It must introduce the setting, characters, and initial conflict or status quo of the protagonist's world before the main action begins.",
    "INCITING_INCIDENT": "The single, pivotal event that disrupts the established Exposition and forces the protagonist to commit to the central dramatic action. It is the moment the main story problem is introduced.",
    "RISING_ACTION": "The series of escalating events, conflicts, and challenges that build tension and progressively lead the narrative toward the climax. This phase develops the protagonist and deepens the conflict through a sequence of increasing stakes and irreversible choices. It is typically the longest section and contains the bulk of the story's action.",
    "CLIMAX": "The moment of highest emotional tension and dramatic action in the story. It is the narrative's turning point, where the central conflict is definitively confronted, resulting in a permanent change to the protagonist's situation.",
    "FALLING_ACTION": "The sequence of events that immediately follows the climax. This phase serves to de-escalate the tension, deal with the immediate consequences of the climax, and pave the way for the story's final outcome.",
    "RESOLUTION": "The conclusion of the entire narrative, where all remaining conflicts are resolved (or explicitly left unresolved), and the new, final state of the protagonist and their world is established. It provides the final thematic statement of the story."
}

# Dictionary mapping each narrative section to its next section in the story structure
narrative_section_mapping = {
    "EXPOSITION": "INCITING_INCIDENT",
    "INCITING_INCIDENT": "RISING_ACTION",
    "RISING_ACTION": "CLIMAX",
    "CLIMAX": "FALLING_ACTION",
    "FALLING_ACTION": "RESOLUTION",
    "RESOLUTION": "__END__"
}
