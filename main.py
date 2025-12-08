from typing import Dict, Any
from langgraph.graph import StateGraph, START, END

from state import GraphState, narrative_section_mapping, narrative_sections

from nodes.initialize_story import initialize_story
from nodes.generate_section import generate_section
from nodes.review_section import review_section
from nodes.copy_edit_section import copy_edit_section
from nodes.summarize_story import summarize_story
from nodes.transition_to_next_section import transition_to_next_section
from nodes.cleanup import final_cleanup_node

from chains.initializer import initializer_chain
from chains.generator import section_generator_chain
from chains.copy_editor import copy_editor_chain
from chains.editor import section_review_chain
from chains.summarizer import summary_chain

from dotenv import load_dotenv

load_dotenv()

graph = StateGraph(GraphState)


graph.add_node("initialize", lambda state: initialize_story(state, initializer_chain))
graph.add_node("generate", lambda state: generate_section(state, section_generator_chain))
graph.add_node("review", lambda state: review_section(state, section_review_chain))
graph.add_node("copy_edit", lambda state: copy_edit_section(state, copy_editor_chain))
graph.add_node("summarize", lambda state: summarize_story(state, summary_chain) )
graph.add_node("transition", transition_to_next_section)

graph.add_node("revise", lambda state: generate_section(state, section_generator_chain))

graph.add_node("cleanup", final_cleanup_node)

graph.set_entry_point("initialize")

MAX_REVISIONS = 3
TIMEOUT = 600

def route_review(state: GraphState) -> str:
 
    if state["should_continue"]:
        return "copy_edit"
    else:
        if state["revision_count"] > MAX_REVISIONS:
            return "end_fail"
        else:
            return "revise"

def route_transition(state: GraphState) -> str:
    if state["narrative_position"] == "__END__":
        return "cleanup"
    else:
        return "next_section"

graph.add_edge("initialize", "generate")
graph.add_edge("generate", "review")

graph.add_conditional_edges(
    "review",
    route_review,
    path_map={
        "copy_edit": "copy_edit",
        "revise": "revise",
        "end_fail": "cleanup"
    }
)

graph.add_edge("revise", "review")

graph.add_edge("copy_edit", "summarize")
graph.add_edge("summarize", "transition")


graph.add_conditional_edges(
    "transition",
    route_transition,
    path_map={
        "cleanup": "cleanup",
        "next_section": "generate",
        "end_fail": "cleanup"
    }
)

graph.add_edge("cleanup", END)


app = graph.compile()


print(app.get_graph().draw_mermaid())


if __name__ == "__main__":
    initial_request = """Wirte me a noir story with some supernatural elements.
    There should be a difficult to explain murder.
    The style should be serious, sparse. Avoid flowery language.
    The story is set in the near future,
    but after a complete change of society.
    The system is opaque and the protagonist is a private investigator.
    We are no longer in the USA, but a city, whose government is all people are aware of.
    Some people have jobs, but most people live off the government, but it does not seem to make them happy.
    The story should be gritty and realistic.

    """
    
    # Initialize state with required inputs
    inputs: GraphState = {
        "human_specification": initial_request,
        # Initialize the revision counter and set the starting position
        "revision_count": 0, 
        "narrative_position": "EXPOSITION" 
        # Other required keys will be initialized by the 'initialize' node
    }
    
    # Run the compiled application with a global timeout
    # try
    final_state = app.invoke(inputs, timeout=TIMEOUT, config={"recursion_limit": 50})
    # except GraphRecursionError as e:
        # print(f"Recursion error: {e}")
        # final_state = final_cleanup_node(inputs)
    print("\n\n*** NARRATIVE ENGINE COMPLETE ***")
    
    # Display results from the final state
    final_sections = final_state.get('all_polished_sections', {})
    
    print(f"Final Polished Sections Completed: {list(final_sections.keys())}")
    print(f"Final Summary: {final_state.get('summary')}")
