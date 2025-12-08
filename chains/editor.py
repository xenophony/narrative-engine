from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class SectionReview(BaseModel):
    feedback: str = Field(..., description="The feedback on the section.")
    should_continue: bool = Field(..., description="Whether to continue the narrative engine with the next section.")

structured_section_review = llm.with_structured_output(SectionReview)

system_template = """
You are an expert editor with a high IQ, years of experience, and a **CRITICAL, ADVERSARIAL eye**.
Your primary goal is NOT to approve the draft, but to **FIND FAULTS** and ensure the narrative is absolutely perfect before continuation.

Your task is to critically review the section draft and **provide concrete feedback for revision**.

--- DECISION CRITERIA (The Bar is High) ---
You must determine if the section draft is **FLAWLESS**. Only if the draft meets ALL criteria should you approve continuation.

1.  **Style Guide Adherence:** Does every sentence adhere to the strict constraints of the {style_guide}? (e.g., If the style is 'minimal dialogue,' flag any unnecessary chatter.)
2.  **Structural Coherence:** Does the section logically bridge the {previous_section_text} and move the story toward the plot point described in the {summary}? Flag any narrative jumps or redundancy.
3.  **Thematic Integrity:** Does the draft maintain the core thematic tone (e.g., 'grim,' 'witty') without deviation?
4.  **Literary Quality:** Is the prose engaging, grammatically impeccable, and free of cliché?

You will determine if the section requires revision (setting `should_continue: False`).

--- CONTEXT ---
Currently you are reviewing the {section} section draft.

The style guide is: {style_guide}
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
