from typing import Dict, Any
from langgraph.graph import StateGraph, START, END
import sys
from pathlib import Path

# Add src directory to Python path for development
src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from narrative_engine.state import GraphState, narrative_section_mapping, narrative_sections

from narrative_engine.nodes.initialize_story_v2 import initialize_story
from narrative_engine.nodes.generate_section_v2 import generate_section
from narrative_engine.nodes.review_section_v2 import review_section
from narrative_engine.nodes.copy_edit_section_v2 import copy_edit_section
from narrative_engine.nodes.summarize_story_v2 import summarize_story
from narrative_engine.nodes.generate_plot import generate_plot
from narrative_engine.nodes.format_section_v2 import format_section
from narrative_engine.nodes.cleanup_v2 import final_cleanup_node
from narrative_engine.nodes.transition_to_next_section_v2 import transition_to_next_section

from narrative_engine.chains.initializer_v2 import create_initializer_chain
from narrative_engine.chains.generator_v2 import create_section_generator_chain
from narrative_engine.chains.editor_v2 import create_section_review_chain
from narrative_engine.chains.copy_editor_v2 import create_copy_editor_chain
from narrative_engine.chains.summarizer_v2 import create_summary_chain
from narrative_engine.chains.plot_generator import create_plot_generator_chain
from langchain_openai import ChatOpenAI
from narrative_engine.chains.formatter import create_formatter_chain

from narrative_engine.utils.reload_state import reload_state

from dotenv import load_dotenv

load_dotenv()

# Initialize language models with appropriate temperature settings
# Lower temperatures for tasks requiring consistency (summary, formatting)
# Higher temperatures for creative tasks (generation, editing)
gpt_5_nano_summary = ChatOpenAI(model="gpt-5-nano", temperature=0.1)
gpt_5_nano_formatter = ChatOpenAI(model="gpt-5-nano", temperature=0.0)
gpt_5_mini = ChatOpenAI(model="gpt-5-mini", temperature=0.1)
gpt_51_create = ChatOpenAI(model="gpt-5.1", temperature=0.8)
gpt_51_edit = ChatOpenAI(model="gpt-5.1", temperature=0.2)

# Alternative configuration for smoke testing (uncomment to use):
gpt_5_mini = ChatOpenAI(model="gpt-5-nano", temperature=0.1)
gpt_51_create = ChatOpenAI(model="gpt-5-nano", temperature=0.8)
gpt_51_edit = ChatOpenAI(model="gpt-5-nano", temperature=0.2)

# Initialize the state graph for narrative generation
builder = StateGraph(GraphState)

# Create processing chains for each stage of narrative generation
section_generator_chain = create_section_generator_chain(gpt_51_create)
section_review_chain = create_section_review_chain(gpt_51_edit)
copy_editor_chain = create_copy_editor_chain(gpt_5_mini)
summary_chain = create_summary_chain(gpt_5_nano_summary)
plot_generator_chain = create_plot_generator_chain(gpt_51_create)
formatter_chain = create_formatter_chain(gpt_5_nano_formatter)
initializer_chain = create_initializer_chain(gpt_51_create)

builder.add_node("entry_router", lambda state: state)
builder.add_node("initialize", lambda state: initialize_story(state, initializer_chain))
builder.add_node("generate_plot", lambda state: generate_plot(state, plot_generator_chain))
builder.add_node("generate", lambda state: generate_section(state, section_generator_chain))
builder.add_node("review", lambda state: review_section(state, section_review_chain))
builder.add_node("copy_edit", lambda state: copy_edit_section(state, copy_editor_chain))
builder.add_node("summarize", lambda state: summarize_story(state, summary_chain) )
builder.add_node("transition", transition_to_next_section)
builder.add_node("format", lambda state: format_section(state, formatter_chain))
builder.add_node("revise", lambda state: generate_section(state, section_generator_chain))

builder.add_node("cleanup", final_cleanup_node)

builder.set_entry_point("entry_router")

# Maximum number of revisions allowed per section before proceeding
MAX_REVISIONS = 5
# Timeout for graph execution in seconds
TIMEOUT = 600


def route_review(state: GraphState) -> str:
    """
    Route decision function for the review node.
    
    Determines whether to proceed to copy editing (if section is approved or max
    revisions reached) or to revise the section again.
    
    Args:
        state: Current graph state
        
    Returns:
        Next node name: "copy_edit" or "revise"
    """
    if state["should_continue"] or state["revision_count"] > MAX_REVISIONS:
        return "copy_edit"
    else:
        return "revise"


def route_transition(state: GraphState) -> str:
    """
    Route decision function for the transition node.
    
    Determines whether to proceed to cleanup (if narrative is complete) or
    continue to the next section.
    
    Args:
        state: Current graph state
        
    Returns:
        Next node name: "cleanup" or "next_section"
    """
    if state["narrative_position"] == "__END__":
        return "cleanup"
    else:
        return "next_section"


def route_entry(state: GraphState) -> str:
    """
    Route decision function for the entry router node.
    
    Determines whether to initialize a new narrative or reload an existing project
    based on the presence of a style guide and current narrative position.
    
    Args:
        state: Current graph state
        
    Returns:
        Next node name: "reload_existing_project" or "initialize"
    """
    print("\nRouting entry point")
    print(f"State keys: {list(state.keys())}")
    if state.get("style_guide") and state.get("narrative_position") != "EXPOSITION":
        return "reload_existing_project"
    else:
        return "initialize"

builder.add_conditional_edges(
    "entry_router",
    route_entry,
    path_map={
        "reload_existing_project": "generate",
        "initialize": "initialize"
    }
)

builder.add_edge("initialize", "generate_plot")
builder.add_edge("generate_plot", "generate")
builder.add_edge("generate", "review")

builder.add_conditional_edges(
    "review",
    route_review,
    path_map={
        "copy_edit": "copy_edit",
        "revise": "revise",
    }
)

builder.add_edge("revise", "review")

builder.add_edge("copy_edit", "summarize")
builder.add_edge("summarize", "format")
builder.add_edge("format", "transition")


builder.add_conditional_edges(
    "transition",
    route_transition,
    path_map={
        "cleanup": "cleanup",
        "next_section": "generate",
        "end_fail": "cleanup"
    }
)

builder.add_edge("cleanup", END)


graph = builder.compile()


print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "restart":
        print("\nRestarting narrative engine")
        restart_state_object = reload_state()
        if restart_state_object:
            print(f"Resuming from section: {restart_state_object['narrative_position']}")
            final_state = graph.invoke(
                restart_state_object, 
                timeout=TIMEOUT, 
                config={"recursion_limit": 50}
            )
            print("\nNarrative engine restart completed")
        else:
            print("Error: Could not load state for restart")
    else:
        # Default narrative specification for testing
        initial_request = """Write me a historical murder mystery set in the waning days of the Roman Republic.
        The story should be set in the city of Rome.
        The story should be set in the year 50 BC.
        Make sure the story is historically accurate, but take some liberties with dialogue and other details where necessary.
        We want a story grounded in history, but with a modern feel. 
        The characters should be engaging and understandable to a modern audience, not set in stone as historical figures.
        Give them realistic motivations and desires.
        The main character is the Tribune of the Plebeians, and is looking into the murder of a young woman.
        """
        
        # Initialize state with required inputs
        # Other required keys will be initialized by the 'initialize' node
        inputs: GraphState = {
            "human_specification": initial_request,
            "revision_count": 0, 
            "narrative_position": "EXPOSITION"
        }
        
        # Run the compiled graph with timeout and recursion limit
        final_state = graph.invoke(
            inputs, 
            timeout=TIMEOUT, 
            config={"recursion_limit": 50}
        )
        
        print("\nNarrative engine execution completed")
        
        # Display results from the final state
        final_sections = final_state.get('all_polished_sections', {})
        
        print(f"Completed sections: {list(final_sections.keys())}")
        print(f"Final summary: {final_state.get('summary', 'N/A')}")
