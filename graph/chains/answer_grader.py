from typing import cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from graph.config import CHAT_MODEL


class GradeAnswer(BaseModel):

    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


llm = ChatOpenAI(model=CHAT_MODEL)
# A Pydantic schema returns that model, but LangChain annotates a broader union.
structured_llm_grader = cast(
    Runnable[LanguageModelInput, GradeAnswer],
    llm.with_structured_output(GradeAnswer),
)

system = """You are a grader assessing whether an answer addresses / resolves a question \n
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader: Runnable[dict[str, str], GradeAnswer] = (
    answer_prompt | structured_llm_grader
)
