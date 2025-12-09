from dotenv import load_dotenv
from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser, PydanticToolsParser
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnablePassthrough

load_dotenv()  # Load environment variables from .env file



def create_initializer_chain(llm):
    """
    Create a LangChain chain for initializing narrative projects from user specifications.
    
    The chain processes user input and generates a style guide that will be used
    throughout the narrative generation process to ensure consistency in tone,
    style, and thematic elements.
    
    Args:
        llm: Language model instance to use for initialization
        
    Returns:
        LangChain Runnable chain that takes user messages and returns a style guide string
    """
    output_parser = StrOutputParser()

    system = """You are an expert narrative engineer. Your task is to initialize the state for a new narrative project based on user input.
    You will be given a user input and you will need to generate a style guide for the narrative.
    The style guide will be used to guide the narrative engine in the creation of the narrative.
    It should be no more than a few paragraphs long.
    """


    initializer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system",system),
            MessagesPlaceholder(variable_name="messages")
        ]
    )    

    initializer_chain = initializer_prompt | llm | output_parser
        
    return initializer_chain
