from dotenv import load_dotenv
from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser, PydanticToolsParser
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnablePassthrough

load_dotenv()  # Load environment variables from .env file

llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class StyleResponse(BaseModel):
    style_guide: str = Field(..., description="A detailed style guide for the narrative based on the users input.")

structured_style_generator = llm.with_structured_output(StyleResponse)

system ="""You are an expert narrative engineer. Your task is to initialize the state for a new narrative project based on user input.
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

initializer_chain = initializer_prompt | structured_style_generator
    
        