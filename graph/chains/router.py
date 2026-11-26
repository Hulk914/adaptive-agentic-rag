from typing import Literal, cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from graph.config import CHAT_MODEL


class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


llm = ChatOpenAI(model=CHAT_MODEL)
# A Pydantic schema returns that model, but LangChain annotates a broader union.
structured_llm_router = cast(
    Runnable[LanguageModelInput, RouteQuery],
    llm.with_structured_output(RouteQuery),
)

system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

question_router: Runnable[dict[str, str], RouteQuery] = (
    route_prompt | structured_llm_router
)
