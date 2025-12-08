from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano", temperature=0.7, max_retries=3)

class SectionDraft(BaseModel):
    """The draft of the section."""
    section_draft: str = Field(..., description="The draft of the narrativesection.")

structured_section_generator = llm.with_structured_output(SectionDraft)

system_template = """You are an expert narrative engineer. Your task is to generate a section of the narrative based on the provided inputs.
The output section should be appropriate to a short story size and used to guide the narrative engine.

--- CRITICAL INSTRUCTIONS ---
1.  **Avoid Repetition (New):** Do NOT repeat atmospheric details, sensory descriptions (like "rain," "rust," or "dusty air"), or thematic phrases used in the {previous_section_text} unless absolutely necessary to the plot. Introduce new, evolving details.
2.  **Maintain Pacing (New):** The narrative must consistently move the plot forward. Do NOT linger on a single scene, internal monologue, or descriptive element for too long. Every sentence must justify its existence by developing character, plot, or conflict.

--- CONTEXT & CONSTRAINTS ---
The style guide is: {style_guide}

The summary is: {summary}

The previous section text is: {previous_section_text}
  (If the previous section is empty, this is the first section being generated.)

You are composing the {section}: {section_description}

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
