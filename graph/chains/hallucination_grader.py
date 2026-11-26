from typing import cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from graph.config import CHAT_MODEL

llm = ChatOpenAI(model=CHAT_MODEL)


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


# A Pydantic schema returns that model, but LangChain annotates a broader union.
structured_llm_grader = cast(
    Runnable[LanguageModelInput, GradeHallucinations],
    llm.with_structured_output(GradeHallucinations),
)

system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

hallucination_grader: Runnable[dict[str, str], GradeHallucinations] = (
    hallucination_prompt | structured_llm_grader
)
