import pytest
from typing import Dict, Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# --- Load Environment Variables ---
load_dotenv()

# --- 1. Import Node Functions (Assuming they now take chain arguments) ---
from nodes.initialize_story import initialize_story
from nodes.generate_section import generate_section
from nodes.review_section import review_section
from nodes.transition_to_next_section import transition_to_next_section
from nodes.summarize_story import summarize_story
from nodes.copy_edit_section import copy_edit_section

# Assuming state components are imported from the 'state' directory
from state import GraphState, narrative_sections, narrative_section_mapping  

# --- 2. Mock Classes for Chain Outputs (Must exist in your schemas.py) ---
class MockSectionReview(BaseModel):
    feedback: str
    should_continue: bool

class MockSummaryResponse(BaseModel):
    summary: str

class MockSectionDraft(BaseModel):
    section_draft: str

class MockCopyEditorResponse(BaseModel):
    edited_section: str
    
# --- 3. Base State Setup ---

BASE_STATE: GraphState = {
    "human_specification": "A comedy about a talking cat and its grumpy owner.",
    "messages": [],
    "style_guide": "Witty, observational, and fast-paced prose with high-contrast dialogue.",
    "previous_section_text": "The opening scene concluded with a sigh.", 
    "all_sections": {},
    "all_polished_sections": {},
    "summary": "The initial status quo of a talking cat and its owner is set.",
    "narrative_position": "EXPOSITION",
    "current_section_draft": "The cat, Bartholomew, demanded tuna. Mr. Henderson pretended not to hear.",
    "draft_feedback": "None.",
    "should_continue": True
}


# --- 4. Mock Invoker Helper ---

class MockChainInvoker:
    """Mock object to simulate a chain with a specific output."""
    def __init__(self, mock_output):
        self.mock_output = mock_output
    
    def invoke(self, input_dict):
        # We can add checks here to ensure the input_dict keys are correct if needed
        return self.mock_output


# --- 5. Corrected Test Functions (Passing Chains as Dependencies) ---


def test_initializer_chain():
    """Tests the initialize_story node for correct output format and initial position."""
    
    mock_style_output = type('MockStyle', (object,), {
        'style_guide': BASE_STATE["style_guide"]
    })
    
    # Instantiate the mock chain
    mock_initializer_chain = MockChainInvoker(mock_style_output)
    
    state_input = {"human_specification": BASE_STATE["human_specification"]}
    # FIX: Pass the mock chain as a dependency
    initialized_story = initialize_story(state_input, mock_initializer_chain)
    
    assert initialized_story["style_guide"] is not None
    assert initialized_story["narrative_position"] == "EXPOSITION"


def test_generate_section():
    """Tests the generate_section node for using context and setting the draft."""
    
    mock_draft_output = MockSectionDraft(section_draft="Bartholomew's monologue was interrupted by a loud, sudden crash.")
    mock_generator_chain = MockChainInvoker(mock_draft_output)

    # FIX: Pass the mock chain as a dependency
    generated_section = generate_section(BASE_STATE.copy(), mock_generator_chain)
    
    assert generated_section["current_section_draft"] == mock_draft_output.section_draft


def test_review_node_accept():
    """Tests the review node when the LLM approves the section (should_continue=True)."""
    
    mock_review_output = MockSectionReview(
        feedback='Flawless adherence to style and structure. Proceed to the next section.',
        should_continue=True
    )
    mock_review_chain = MockChainInvoker(mock_review_output)

    # FIX: Pass the mock chain as a dependency
    state_update = review_section(BASE_STATE.copy(), mock_review_chain)
    
    assert state_update["should_continue"] == True
    assert "Flawless" in state_update["draft_feedback"]


def test_review_node_reject():
    """Tests the review node when the LLM rejects the section (should_continue=False)."""
    
    mock_review_output = MockSectionReview(
        feedback='The dialogue is too verbose; simplify using internal monologue as per the style guide.',
        should_continue=False
    )
    mock_review_chain = MockChainInvoker(mock_review_output)

    # FIX: Pass the mock chain as a dependency
    state_update = review_section(BASE_STATE.copy(), mock_review_chain)
    
    assert state_update["should_continue"] == False
    assert "too verbose" in state_update["draft_feedback"]


def test_transition_node_advance():
    """Tests successful state transition, moving the section key and archiving the draft."""
    # This node doesn't invoke a chain, so no dependency injection is needed here
    
    state_update = transition_to_next_section(BASE_STATE.copy())
    
    assert state_update["narrative_position"] == "INCITING_INCIDENT"
    assert state_update["previous_section_text"] == BASE_STATE["current_section_draft"]


def test_transition_node_end_condition():
    """Tests that the graph correctly signals the end after the final section (RESOLUTION)."""
    
    end_state = BASE_STATE.copy()
    end_state["narrative_position"] = "RESOLUTION"
    
    state_update = transition_to_next_section(end_state)
    
    assert state_update["narrative_position"] == "__END__"


def test_summarize_story_update():
    """Tests that the summarizer node correctly updates the full summary state variable."""
    
    mock_summary_output = MockSummaryResponse(
        summary='The talking cat, Bartholomew, revealed his power, shattering Mr. Henderson’s reality and setting the grim comedy in motion.'
    )
    mock_summary_chain = MockChainInvoker(mock_summary_output)
    
    # FIX: Pass the mock chain as a dependency
    state_update = summarize_story(BASE_STATE.copy(), mock_summary_chain)
    
    assert state_update["summary"] == mock_summary_output.summary


def test_copy_edit_section_archive_and_overwrite():
    """
    Tests that the copy editor node archives the raw draft before replacing it 
    with the polished version.
    """
    unedited_draft = BASE_STATE["current_section_draft"]
    
    mock_edit_output = MockCopyEditorResponse(
        edited_section=unedited_draft.replace("demanded tuna.", "demanded tuna with contempt.")
    )
    mock_copy_editor_chain = MockChainInvoker(mock_edit_output)
    
    # FIX: Pass the mock chain as a dependency
    state_update = copy_edit_section(BASE_STATE.copy(), mock_copy_editor_chain)

    assert state_update["all_sections"]["EXPOSITION"] == unedited_draft
    assert state_update["current_section_draft"] == mock_edit_output.edited_section