from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()



class SectionDraft(BaseModel):
    """Container for a generated narrative section draft."""
    section_draft: str = Field(..., description="The draft text of the narrative section.")


def create_section_generator_chain(llm):
    """
    Create a LangChain chain for generating narrative section drafts.
    
    The chain generates section content based on style guidelines, narrative outline,
    previous context, and any revision feedback. It enforces pacing, avoids repetition,
    and ensures the narrative moves forward consistently.
    
    Args:
        llm: Language model instance to use for generation
        
    Returns:
        LangChain Runnable chain that takes section context and returns SectionDraft
    """
    structured_section_generator = llm.with_structured_output(SectionDraft)

    system_template = """You are an expert narrative engineer. Your task is to generate a section of the narrative based on the provided inputs.
The output section should be appropriate to a short story size and used to guide the narrative engine.

--- CRITICAL INSTRUCTIONS ---
1.  **Avoid Repetition:** Do NOT repeat atmospheric details, sensory descriptions (like "rain," "rust," or "dusty air"), or thematic phrases used in the {previous_section_text} unless absolutely necessary to the plot. Introduce new, evolving details.
2.  **Maintain Pacing:** The narrative must consistently move the plot forward. Do NOT linger on a single scene, internal monologue, or descriptive element for too long. Every sentence must justify its existence by developing character, plot, or conflict.
3.  **Language:** THE STORY MUST BE IN ENGLISH LANGUAGE.

--- NARRATIVE PLAN ---
You are composing the {section}. The story must follow the plan provided below.
The narrative outline for this section is: **{narrative_outline}** (This is your specific plan of action derived from the Plot Agent.)

--- CONTEXT & CONSTRAINTS ---
The style guide is: {style_guide}

The previous section text is: {previous_section_text}
(If the previous section is empty, this is the first section being generated.)

The summary is: {summary}

--- ITERATION INSTRUCTION ---
The feedback is: {feedback}
(If the feedback is 'None' or empty, assume the previous draft was acceptable, and proceed with the generation of this new section.)
"""


    section_generator_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "Generate the {section}")
        ]
    )
    section_generator_chain = (
        RunnablePassthrough()
        | section_generator_prompt
        | structured_section_generator
    )
    return section_generator_chain
