from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class CopyEditorResponse(BaseModel):
    edited_section: str = Field(..., description="The edited text from the copy editor.")

structured_copy_editor_response = llm.with_structured_output(CopyEditorResponse)
system_template ="""You are an expert copy editor with a high IQ, and years of experience.
Your task is to edit the section draft and provide a revised version of the section.
You are not allowed to change the meaning of the section draft.
The section draft should remain substantially the same.
The edited section should be coherent with the style guide, and the previous section text and summary if available.
The edited section should be no more than a few paragraphs long.

Your job is to polish the section draft to make it more engaging and readable.
Correct any grammar, punctuation, spelling, and formatting errors.
Ensure the section draft is coherent with the style guide, and the previous section text and summary if available.

The style guide is: {style_guide}
The summary is: {summary}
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