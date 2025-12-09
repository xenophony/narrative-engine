"""
Tests for v2 chain creation functions.

These tests verify that chain creation functions return properly structured
LangChain runnables with correct prompt templates and output schemas.
"""
import pytest
from unittest.mock import MagicMock, patch
from langchain_openai import ChatOpenAI

from narrative_engine.chains.generator_v2 import create_section_generator_chain, SectionDraft
from narrative_engine.chains.editor_v2 import create_section_review_chain, SectionReview
from narrative_engine.chains.copy_editor_v2 import create_copy_editor_chain, CopyEditorResponse
from narrative_engine.chains.summarizer_v2 import create_summary_chain, SummaryResponse
from narrative_engine.chains.plot_generator import create_plot_generator_chain, NarrativeOutline
from narrative_engine.chains.initializer_v2 import create_initializer_chain
from narrative_engine.chains.formatter import create_formatter_chain


def test_create_section_generator_chain():
    """Test that section generator chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    chain = create_section_generator_chain(mock_llm)
    
    # Verify LLM was configured with structured output
    mock_llm.with_structured_output.assert_called_once_with(SectionDraft)
    # Verify chain is callable (runnable)
    assert chain is not None


def test_create_section_review_chain():
    """Test that section review chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    chain = create_section_review_chain(mock_llm)
    
    # Verify LLM was configured with structured output
    mock_llm.with_structured_output.assert_called_once_with(SectionReview)
    assert chain is not None


def test_create_copy_editor_chain():
    """Test that copy editor chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    chain = create_copy_editor_chain(mock_llm)
    
    # Verify LLM was configured with structured output
    mock_llm.with_structured_output.assert_called_once_with(CopyEditorResponse)
    assert chain is not None


def test_create_summary_chain():
    """Test that summary chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    chain = create_summary_chain(mock_llm)
    
    # Verify LLM was configured with structured output
    mock_llm.with_structured_output.assert_called_once_with(SummaryResponse)
    assert chain is not None


def test_create_plot_generator_chain():
    """Test that plot generator chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    chain = create_plot_generator_chain(mock_llm)
    
    # Verify LLM was configured with structured output
    mock_llm.with_structured_output.assert_called_once_with(NarrativeOutline)
    assert chain is not None


def test_create_initializer_chain():
    """Test that initializer chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    
    chain = create_initializer_chain(mock_llm)
    
    # Initializer uses StrOutputParser, not structured output
    assert chain is not None


def test_create_formatter_chain():
    """Test that formatter chain is created with correct structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    
    chain = create_formatter_chain(mock_llm)
    
    # Formatter uses StrOutputParser, not structured output
    assert chain is not None


def test_section_draft_model():
    """Test SectionDraft Pydantic model structure."""
    draft = SectionDraft(section_draft="Test draft text")
    assert draft.section_draft == "Test draft text"
    
    # Test validation
    with pytest.raises(Exception):  # Should raise validation error for missing field
        SectionDraft()


def test_section_review_model():
    """Test SectionReview Pydantic model structure."""
    review = SectionReview(feedback="Good work", should_continue=True)
    assert review.feedback == "Good work"
    assert review.should_continue is True
    
    review_false = SectionReview(feedback="Needs revision", should_continue=False)
    assert review_false.should_continue is False


def test_narrative_outline_model():
    """Test NarrativeOutline Pydantic model structure."""
    outline = NarrativeOutline(
        EXPOSITION="Exposition text",
        INCITING_INCIDENT="Inciting incident text",
        RISING_ACTION="Rising action text",
        CLIMAX="Climax text",
        FALLING_ACTION="Falling action text",
        RESOLUTION="Resolution text"
    )
    
    assert outline.EXPOSITION == "Exposition text"
    assert outline.INCITING_INCIDENT == "Inciting incident text"
    assert outline.RISING_ACTION == "Rising action text"
    assert outline.CLIMAX == "Climax text"
    assert outline.FALLING_ACTION == "Falling action text"
    assert outline.RESOLUTION == "Resolution text"
    
    # Test that all required fields are present
    with pytest.raises(Exception):  # Should raise validation error for missing fields
        NarrativeOutline(EXPOSITION="Only one field")


def test_chain_invocation_structure():
    """Test that chains can be invoked with expected input structure."""
    mock_llm = MagicMock(spec=ChatOpenAI)
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    
    # Test generator chain
    chain = create_section_generator_chain(mock_llm)
    
    # Verify the chain structure allows invocation
    # (Actual invocation would require a real LLM, so we just check structure)
    assert chain is not None
    assert hasattr(chain, 'invoke') or hasattr(chain, '__call__')
