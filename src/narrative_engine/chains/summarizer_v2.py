from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

# llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class SummaryResponse(BaseModel):
    """Container for narrative summary text."""
    summary: str = Field(..., description="Updated summary of the narrative including all completed sections.")


def create_summary_chain(llm):
    """
    Create a LangChain chain for generating and updating narrative summaries.
    
    The chain maintains a running summary of the narrative that incorporates
    each newly completed section. The summary is used to provide context for
    subsequent section generation, ensuring narrative continuity.
    
    Args:
        llm: Language model instance to use for summarization
        
    Returns:
        LangChain Runnable chain that takes narrative context and returns SummaryResponse
    """
    structured_summary_response = llm.with_structured_output(SummaryResponse)

    system_template ="""You are an expert narrative engineer. 
    Your task is to take an existing summary and update it with a summary of the latest section.
    You should ensure the summary is coherent with the style guide, narrative outline and the previous summary if available.
    Add your summary of the new section to the previous summary.

    The style guide is: {style_guide}
    The narrative outline is: {narrative_outline}
    The previous summary is: {summary}
    The new section to be summarized is: {previous_section_text}
    """

    summary_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Summarize the narrative based on the style guide, narrative outline, summary, previous section text and current section draft."),
        ]
    )

    summary_chain = (   
        RunnablePassthrough()
        | summary_prompt
        | structured_summary_response
    )
    return summary_chain
