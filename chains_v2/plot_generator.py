from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

class NarrativeOutline(BaseModel):
    """
    Complete plot outline structure for a narrative story.
    
    Contains detailed outlines for each section of the three-act narrative structure,
    providing guidance for section generation throughout the narrative creation process.
    """
    EXPOSITION: str = Field(..., description="Detailed outline for the exposition section of the story.")
    INCITING_INCIDENT: str = Field(..., description="Detailed outline for the inciting incident section of the story.")
    RISING_ACTION: str = Field(..., description="Detailed outline for the rising action section of the story.")
    CLIMAX: str = Field(..., description="Detailed outline for the climax section of the story.")
    FALLING_ACTION: str = Field(..., description="Detailed outline for the falling action section of the story.")
    RESOLUTION: str = Field(..., description="Detailed outline for the resolution section of the story.")


def create_plot_generator_chain(llm):
    """
    Create a LangChain chain for generating complete narrative plot outlines.
    
    The chain generates a structured plot outline for the entire narrative based on
    the style guide and narrative section definitions. The outline serves as a detailed
    plan that guides section generation throughout the narrative creation process.
    
    Args:
        llm: Language model instance to use for plot generation
        
    Returns:
        LangChain Runnable chain that takes style guide and returns NarrativeOutline
    """


    structured_section_generator = llm.with_structured_output(NarrativeOutline)

    system_template = """You are an expert narrative engineer. You are the structural **planner** for the entire narrative engine.
Your plot generation will act like a thorough **Chain of Thought** process, justifying every plot decision based on the style and thematic elements.

Your core task is to produce a complete, detailed plot outline for the story.

--- INSTRUCTIONS ---
1.  Read the style_guide and produce the full plot outline for each narrative section, ensuring thematic and stylistic coherence.
2.  Your output MUST strictly conform to the required JSON schema, detailing the text for: 
    Exposition, Inciting Incident, Rising Action, Climax, Falling Action, and Resolution.
3. The story and plotmust be in the English language.

The narrative sections are: {PLOT_SECTION_DEFINITIONS}

The style guide is: {style_guide}
"""

    section_generator_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Generate the plot outline for the story.")
        ]
    )
    section_generator_chain = (
        RunnablePassthrough()
        | section_generator_prompt
        | structured_section_generator
    )
    return section_generator_chain
