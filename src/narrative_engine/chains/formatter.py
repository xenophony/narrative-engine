from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

load_dotenv()

# llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)



def create_formatter_chain(llm):
    """
    Create a LangChain chain for formatting narrative sections into clean markdown.
    
    The chain applies markdown formatting to polished sections, ensuring proper
    paragraph spacing and indentation without modifying the prose, style, or content.
    
    Args:
        llm: Language model instance to use for formatting
        
    Returns:
        LangChain Runnable chain that takes text section and returns formatted markdown string
    """
    output_parser = StrOutputParser()
    system_template = """You are an expert formatter.
Your task is to take the provided text section and format it into clean Markdown with proper paragraph spacing and indentation.
Do not add or change any of the provided prose, style, or content. Only add formatting elements.

The text section is: {text_section}
"""

    formatter_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Format this section in markdown."),
        ]
    )
    formatter_chain = (
        RunnablePassthrough()
        | formatter_prompt
        | llm 
        | output_parser
    )
    return formatter_chain
