from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

# llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class CopyEditorResponse(BaseModel):
    """Container for copy-edited section text."""
    edited_section: str = Field(..., description="The polished and copy-edited version of the section.")


def create_copy_editor_chain(llm):
    """
    Create a LangChain chain for copy editing approved narrative sections.
    
    The chain performs final polish on approved sections, correcting grammar,
    punctuation, spelling, and formatting while preserving the original meaning.
    Incorporates any minor changes requested during the review process.
    
    Args:
        llm: Language model instance to use for copy editing
        
    Returns:
        LangChain Runnable chain that takes section context and returns CopyEditorResponse
    """
    structured_copy_editor_response = llm.with_structured_output(CopyEditorResponse)
    system_template ="""You are an expert copy editor with a high IQ, and years of experience.
    Your task is to edit the section draft and provide a revised version of the section.
    You are not allowed to change the meaning of the section draft.
    The section draft should remain substantially the same.
    The edited section should be coherent with the style guide, and the previous section text and summary if available.
    The edited section should follow the narrative outline for this section.

    Your job is to polish the section draft to make it more engaging and readable.
    Correct any grammar, punctuation, spelling, and formatting errors.
    Ensure the section draft is coherent with the style guide, and the previous section text and summary if available.

    There may be minor changes requested by the editor. You should be able to handle these requests.

    The editor's feedback is: {feedback}

    The style guide is: {style_guide}
    The summary is: {summary}
    The narrative outline for this section is: {narrative_outline}
    The previous section text is: {previous_section_text}
    The section draft is: {section_draft}
    """

    copy_editor_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Edit the section draft and provide a revised version of the section."),
        ]
    )
    copy_editor_chain = (
        RunnablePassthrough()
        | copy_editor_prompt
        | structured_copy_editor_response
    )
    return copy_editor_chain
