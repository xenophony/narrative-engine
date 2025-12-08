from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class SummaryResponse(BaseModel):
    summary: str = Field(..., description="A summary of the narrative.")
    

structured_summary_response = llm.with_structured_output(SummaryResponse)

system_template ="""You are an expert narrative engineer. 
Your task is to take an existing summary and update it with a summary of the latest section.
You should ensure the summary is coherent with the style guide, and the previous summary if available.
Add your summary of the new section to the previous summary.

The style guide is: {style_guide}
The previous summary is: {summary}
The new section to be summarized is: {previous_section_text}
"""

summary_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_template),
        ("human", "Summarize the narrative based on the style guide, summary, previous section text and current section draft."),
    ]
)

summary_chain = (   
    RunnablePassthrough()
    | summary_prompt
    | structured_summary_response
)