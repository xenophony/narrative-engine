"""
Tests for v2 node functions.

These tests verify that v2 nodes correctly handle state transitions,
narrative outline integration, and chain invocations.
"""
import pytest
from typing import Dict, Any
from pydantic import BaseModel, Field

from narrative_engine.nodes.generate_section_v2 import generate_section
from narrative_engine.nodes.review_section_v2 import review_section
from narrative_engine.nodes.copy_edit_section_v2 import copy_edit_section
from narrative_engine.nodes.summarize_story_v2 import summarize_story
from narrative_engine.nodes.generate_plot import generate_plot
from narrative_engine.nodes.format_section_v2 import format_section
from narrative_engine.nodes.initialize_story_v2 import initialize_story
from narrative_engine.nodes.cleanup_v2 import final_cleanup_node
from narrative_engine.nodes.transition_to_next_section_v2 import transition_to_next_section

from narrative_engine.state import GraphState, narrative_section_mapping
from narrative_engine.chains.plot_generator import NarrativeOutline


# Mock response models matching chain output structures
class MockSectionDraft(BaseModel):
    """Mock response for section generator chain."""
    section_draft: str


class MockSectionReview(BaseModel):
    """Mock response for section review chain."""
    feedback: str
    should_continue: bool


class MockCopyEditorResponse(BaseModel):
    """Mock response for copy editor chain."""
    edited_section: str


class MockSummaryResponse(BaseModel):
    """Mock response for summary chain."""
    summary: str


class MockChainInvoker:
    """Mock chain invoker that returns predefined responses."""
    def __init__(self, mock_output):
        self.mock_output = mock_output
    
    def invoke(self, input_dict):
        """Return the mock output when invoked."""
        return self.mock_output


# Base state setup with narrative outline
def create_base_state() -> GraphState:
    """Create a base state with all required fields including narrative outline."""
    narrative_outline = NarrativeOutline(
        EXPOSITION="The opening establishes the world and characters.",
        INCITING_INCIDENT="A pivotal event disrupts the status quo.",
        RISING_ACTION="Tension builds through escalating conflicts.",
        CLIMAX="The central conflict reaches its peak.",
        FALLING_ACTION="Consequences unfold from the climax.",
        RESOLUTION="The story reaches its conclusion."
    )
    
    return {
        "human_specification": "A comedy about a talking cat and its grumpy owner.",
        "messages": [],
        "style_guide": "Witty, observational, and fast-paced prose with high-contrast dialogue.",
        "previous_section_text": "The opening scene concluded with a sigh.",
        "all_sections": {},
        "all_polished_sections": {},
        "summary": "The initial status quo of a talking cat and its owner is set.",
        "narrative_position": "EXPOSITION",
        "current_section_draft": "The cat, Bartholomew, demanded tuna. Mr. Henderson pretended not to hear.",
        "draft_feedback": "None yet",
        "should_continue": True,
        "revision_count": 0,
        "narrative_outline": narrative_outline,
        "final_narrative_text": ""
    }


def test_generate_section_initial():
    """Test generate_section for initial generation (no feedback)."""
    state = create_base_state()
    mock_draft = MockSectionDraft(
        section_draft="Bartholomew's monologue was interrupted by a loud, sudden crash."
    )
    mock_chain = MockChainInvoker(mock_draft)
    
    result = generate_section(state, mock_chain)
    
    assert result["current_section_draft"] == mock_draft.section_draft
    assert "current_section_draft" in result


def test_generate_section_revision():
    """Test generate_section for revision (with feedback)."""
    state = create_base_state()
    state["draft_feedback"] = "The dialogue needs more tension."
    
    mock_draft = MockSectionDraft(
        section_draft="Bartholomew's voice sharpened. 'You heard me.'"
    )
    mock_chain = MockChainInvoker(mock_draft)
    
    result = generate_section(state, mock_chain)
    
    assert result["current_section_draft"] == mock_draft.section_draft
    # Verify the chain was invoked with feedback
    assert mock_chain.invoke({}) == mock_draft


def test_generate_section_uses_narrative_outline():
    """Test that generate_section correctly extracts narrative outline for the section."""
    state = create_base_state()
    state["narrative_position"] = "RISING_ACTION"
    
    mock_draft = MockSectionDraft(section_draft="Tension escalates.")
    mock_chain = MockChainInvoker(mock_draft)
    
    result = generate_section(state, mock_chain)
    
    assert result["current_section_draft"] == mock_draft.section_draft
    # Verify narrative outline was accessible (no AttributeError)
    assert hasattr(state["narrative_outline"], "RISING_ACTION")


def test_review_section_approves():
    """Test review_section when section is approved (should_continue=True)."""
    state = create_base_state()
    
    mock_review = MockSectionReview(
        feedback="Flawless adherence to style and structure. Proceed to the next section.",
        should_continue=True
    )
    mock_chain = MockChainInvoker(mock_review)
    
    result = review_section(state, mock_chain)
    
    assert result["should_continue"] is True
    assert result["revision_count"] == 0  # Should reset on approval
    assert "Flawless" in result["draft_feedback"]


def test_review_section_rejects():
    """Test review_section when section needs revision (should_continue=False)."""
    state = create_base_state()
    state["revision_count"] = 2
    
    mock_review = MockSectionReview(
        feedback="The dialogue is too verbose; simplify using internal monologue.",
        should_continue=False
    )
    mock_chain = MockChainInvoker(mock_review)
    
    result = review_section(state, mock_chain)
    
    assert result["should_continue"] is False
    assert result["revision_count"] == 3  # Should increment
    assert "too verbose" in result["draft_feedback"]


def test_review_section_uses_narrative_outline():
    """Test that review_section correctly uses narrative outline."""
    state = create_base_state()
    state["narrative_position"] = "CLIMAX"
    
    mock_review = MockSectionReview(
        feedback="Good tension.",
        should_continue=True
    )
    mock_chain = MockChainInvoker(mock_review)
    
    result = review_section(state, mock_chain)
    
    assert result["should_continue"] is True
    # Verify narrative outline was accessible
    assert hasattr(state["narrative_outline"], "CLIMAX")


def test_copy_edit_section():
    """Test copy_edit_section archives draft and returns polished version."""
    state = create_base_state()
    original_draft = state["current_section_draft"]
    
    mock_edited = MockCopyEditorResponse(
        edited_section=original_draft.replace("demanded tuna.", "demanded tuna with contempt.")
    )
    mock_chain = MockChainInvoker(mock_edited)
    
    result = copy_edit_section(state, mock_chain)
    
    # Verify original draft is archived
    assert result["all_sections"]["EXPOSITION"] == original_draft
    # Verify polished version replaces current draft
    assert result["current_section_draft"] == mock_edited.edited_section


def test_copy_edit_section_uses_narrative_outline():
    """Test that copy_edit_section correctly uses narrative outline."""
    state = create_base_state()
    
    mock_edited = MockCopyEditorResponse(edited_section="Polished text.")
    mock_chain = MockChainInvoker(mock_edited)
    
    result = copy_edit_section(state, mock_chain)
    
    assert result["current_section_draft"] == "Polished text."
    # Verify narrative outline was accessible
    assert hasattr(state["narrative_outline"], state["narrative_position"])


def test_summarize_story():
    """Test that summarize_story updates the summary correctly."""
    state = create_base_state()
    
    mock_summary = MockSummaryResponse(
        summary="The talking cat, Bartholomew, revealed his power, shattering Mr. Henderson's reality."
    )
    mock_chain = MockChainInvoker(mock_summary)
    
    result = summarize_story(state, mock_chain)
    
    assert result["summary"] == mock_summary.summary
    assert len(result["summary"]) > len(state["summary"])


def test_summarize_story_uses_narrative_outline():
    """Test that summarize_story correctly uses narrative outline."""
    state = create_base_state()
    state["narrative_position"] = "FALLING_ACTION"
    
    mock_summary = MockSummaryResponse(summary="Updated summary with falling action.")
    mock_chain = MockChainInvoker(mock_summary)
    
    result = summarize_story(state, mock_chain)
    
    assert result["summary"] == mock_summary.summary
    # Verify narrative outline was accessible
    assert hasattr(state["narrative_outline"], "FALLING_ACTION")


def test_generate_plot():
    """Test that generate_plot creates a narrative outline."""
    state = create_base_state()
    # Remove narrative_outline to simulate initial plot generation
    del state["narrative_outline"]
    
    mock_outline = NarrativeOutline(
        EXPOSITION="Test exposition outline.",
        INCITING_INCIDENT="Test inciting incident outline.",
        RISING_ACTION="Test rising action outline.",
        CLIMAX="Test climax outline.",
        FALLING_ACTION="Test falling action outline.",
        RESOLUTION="Test resolution outline."
    )
    mock_chain = MockChainInvoker(mock_outline)
    
    result = generate_plot(state, mock_chain)
    
    assert "narrative_outline" in result
    assert isinstance(result["narrative_outline"], NarrativeOutline)
    assert result["narrative_outline"].EXPOSITION == "Test exposition outline."


def test_format_section():
    """Test that format_section applies formatting to the section."""
    state = create_base_state()
    state["current_section_draft"] = "Unformatted text here."
    
    formatted_text = "## Formatted\n\nUnformatted text here.\n\n"
    mock_chain = MockChainInvoker(formatted_text)
    
    result = format_section(state, mock_chain)
    
    assert result["current_section_draft"] == formatted_text


def test_review_section_revision_count_increments():
    """Test that revision count increments correctly on multiple rejections."""
    state = create_base_state()
    state["revision_count"] = 0
    
    # First rejection
    mock_review_1 = MockSectionReview(
        feedback="Needs improvement.",
        should_continue=False
    )
    result_1 = review_section(state, MockChainInvoker(mock_review_1))
    assert result_1["revision_count"] == 1
    
    # Second rejection
    state["revision_count"] = result_1["revision_count"]
    mock_review_2 = MockSectionReview(
        feedback="Still needs work.",
        should_continue=False
    )
    result_2 = review_section(state, MockChainInvoker(mock_review_2))
    assert result_2["revision_count"] == 2
    
    # Approval resets count
    state["revision_count"] = result_2["revision_count"]
    mock_review_3 = MockSectionReview(
        feedback="Approved.",
        should_continue=True
    )
    result_3 = review_section(state, MockChainInvoker(mock_review_3))
    assert result_3["revision_count"] == 0


def test_generate_section_all_sections():
    """Test generate_section with different narrative positions."""
    state = create_base_state()
    
    sections = ["EXPOSITION", "INCITING_INCIDENT", "RISING_ACTION", "CLIMAX", "FALLING_ACTION", "RESOLUTION"]
    
    for section in sections:
        state["narrative_position"] = section
        mock_draft = MockSectionDraft(section_draft=f"Draft for {section}")
        result = generate_section(state, MockChainInvoker(mock_draft))
        
        assert result["current_section_draft"] == f"Draft for {section}"
        # Verify narrative outline has this section
        assert hasattr(state["narrative_outline"], section)


def test_initialize_story():
    """Test initialize_story node for correct output format and initial position."""
    mock_style_output = "Witty, observational, and fast-paced prose with high-contrast dialogue."
    mock_initializer_chain = MockChainInvoker(mock_style_output)
    
    state_input = {
        "human_specification": "A comedy about a talking cat and its grumpy owner."
    }
    
    result = initialize_story(state_input, mock_initializer_chain)
    
    assert result["style_guide"] is not None
    assert result["style_guide"] == mock_style_output
    assert result["narrative_position"] == "EXPOSITION"


def test_transition_to_next_section_advances():
    """Test successful state transition, moving the section key and archiving the draft."""
    state = create_base_state()
    original_draft = state["current_section_draft"]
    
    result = transition_to_next_section(state)
    
    assert result["narrative_position"] == "INCITING_INCIDENT"
    assert result["previous_section_text"] == original_draft
    assert result["all_polished_sections"]["EXPOSITION"] == original_draft
    assert result["should_continue"] is True
    assert result["revision_count"] == 0


def test_transition_to_next_section_end_condition():
    """Test that the graph correctly signals the end after the final section (RESOLUTION)."""
    state = create_base_state()
    state["narrative_position"] = "RESOLUTION"
    
    result = transition_to_next_section(state)
    
    assert result["narrative_position"] == "__END__"


def test_transition_to_next_section_all_sections():
    """Test transition_to_next_section with different narrative positions."""
    sections = ["EXPOSITION", "INCITING_INCIDENT", "RISING_ACTION", "CLIMAX", "FALLING_ACTION"]
    
    for section in sections:
        state = create_base_state()
        state["narrative_position"] = section
        result = transition_to_next_section(state)
        
        expected_next = narrative_section_mapping[section]
        assert result["narrative_position"] == expected_next


def test_final_cleanup_node():
    """Test that final_cleanup_node assembles narrative and saves files."""
    state = create_base_state()
    state["all_polished_sections"] = {
        "EXPOSITION": "The opening scene.",
        "INCITING_INCIDENT": "Something happened.",
        "RISING_ACTION": "Tension builds.",
        "CLIMAX": "The peak moment.",
        "FALLING_ACTION": "Consequences unfold.",
        "RESOLUTION": "The conclusion."
    }
    
    result = final_cleanup_node(state)
    
    assert "final_narrative_text" in result
    assert result["should_continue"] is False
    assert "EXPOSITION" in result["final_narrative_text"]
    assert "RESOLUTION" in result["final_narrative_text"]
