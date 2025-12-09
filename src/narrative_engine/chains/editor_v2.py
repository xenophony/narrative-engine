from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()



class SectionReview(BaseModel):
    """Container for section review results and feedback."""
    feedback: str = Field(..., description="Detailed feedback on the section draft quality and needed improvements.")
    should_continue: bool = Field(..., description="Whether the section is approved to proceed to copy editing.")


def create_section_review_chain(llm):
    """
    Create a LangChain chain for critically reviewing narrative section drafts.
    
    The chain performs adversarial review of section drafts, evaluating them against
    style guide adherence, structural coherence, thematic integrity, and literary quality.
    Provides detailed feedback and determines if the section is ready for copy editing
    or requires revision.
    
    Args:
        llm: Language model instance to use for review
        
    Returns:
        LangChain Runnable chain that takes section context and returns SectionReview
    """
    structured_section_review = llm.with_structured_output(SectionReview)

    system_template = """
    You are an expert editor with a high IQ, years of experience, and a **CRITICAL, ADVERSARIAL eye**.
    Your primary goal is NOT to approve the draft, but to **FIND FAULTS** and ensure the narrative is coherent before continuation.

    Your task is to critically review the section draft and **provide concrete feedback for revision**.

    --- DECISION CRITERIA (The Bar is High) ---
    You must determine if the section draft ready to move on to copy editing. Only if the draft meets ALL criteria should you approve continuation.

    1.  **Style Guide Adherence:** Does every sentence adhere to the strict constraints of the style guide? (e.g., If the style is 'minimal dialogue,' flag any unnecessary chatter.)
    2.  **Structural Coherence:** Does the section logically bridge the previous_section_text moving forward with the narrative outline? Flag any narrative jumps or redundancy.
    3.  **Thematic Integrity:** Does the draft maintain the core thematic tone (e.g., 'grim,' 'witty') without deviation?
    4.  **Literary Quality:** Is the prose engaging, and free of cliché?
    5.  **Minor Changes:** If the needed changes are minor, and the draft is otherwise good, you should approve continuation, the copy editor will handle minor changes.

    You will determine if the section requires revision (setting `should_continue: False`).

    --- CONTEXT ---
    Currently you are reviewing the {section} section draft.

   

    The narrative outline for this section is: {narrative_outline}

    The style guide is: {style_guide}
     The current summary is: {summary}
    The previous section text is: {previous_section_text}
    The section draft is: {section_draft}
    The previous feedback was: {feedback} (Use this to check if prior issues were fixed.)
    """

    section_review_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Review the {section} section draft and determine if it should transition to the {next_section} section."),
        ]
    )
    section_review_chain = (
    RunnablePassthrough()
        | section_review_prompt
        | structured_section_review
    )
    return section_review_chain
