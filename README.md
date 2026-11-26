# Adaptive Agentic RAG

A Python project that uses LangGraph to route questions between a local knowledge base and web search, generate an answer, and evaluate it before returning the result.

The workflow combines retrieval-augmented generation (RAG), document relevance grading, grounding checks, and answer relevance checks. It is a command-line learning and portfolio project; it does not include a web UI or an HTTP API.

## What it does

- Routes questions about agents, prompt engineering, and adversarial attacks to a Chroma vector store.
- Routes other questions to Tavily web search.
- Grades retrieved documents and keeps the relevant ones.
- Supplements retrieval with web search when any retrieved document is graded irrelevant.
- Generates a concise answer using the collected document text.
- Checks whether the answer is grounded in the documents and addresses the question.
- Retries generation for unsupported answers, or searches the web again when an answer fails to resolve the question.
- Uses Pydantic models for structured routing and grading results.

These checks are model judgments, not guarantees of factual accuracy.

## Workflow

```mermaid
flowchart TD
    Q[Question] --> R{Route question}
    R -->|Knowledge base topic| V[Retrieve from Chroma]
    R -->|Other topic| W[Tavily web search]
    V --> D[Grade retrieved documents]
    D -->|All documents relevant| G[Generate answer]
    D -->|Any irrelevant document| W
    W --> G
    G --> H{Grounded in documents?}
    H -->|No| G
    H -->|Yes| A{Addresses the question?}
    A -->|No| W
    A -->|Yes| E[Return final state]
```

LangGraph controls the transitions. LangChain connects prompts, model calls, retrievers, and output parsers. Documents remain `Document` objects in graph state and their `page_content` is joined into text before generation and grounding evaluation.

## Technology and skills demonstrated

| Technology / skill | Role in this project |
| --- | --- |
| Python 3.13+ and type hints | Application code, typed graph state, and typed chain outputs |
| LangGraph | State-based orchestration, conditional routing, and retry loops |
| LangChain | Prompt templates, runnable composition, and retrieval |
| OpenAI chat models | Routing, generation, and structured grading |
| OpenAI embeddings | Converting article chunks and queries into vectors |
| Chroma | Persistent local vector search |
| Tavily | Web search for questions outside the indexed topics or weak answers |
| Unstructured | Loading and parsing source articles |
| Token-based text splitting | Preparing documents for embedding and retrieval |
| Pydantic | Validating structured model responses |
| pytest | Integration checks for document relevance grading |
| uv | Dependency management and a committed dependency lockfile |
| Git and environment configuration | Keeping credentials, local indexes, and generated files out of version control |

## Project structure

```text
agentic-rag/
├── .env.example                  # Safe configuration template
├── .gitignore
├── README.md
├── pyproject.toml
├── uv.lock
├── main.py                       # Application entry point and initial state
├── ingestion.py                  # Article ingestion and persistent retriever
└── graph/
    ├── config.py                 # Loads .env and selects the chat model
    ├── consts.py                 # Graph node names
    ├── state.py                  # GraphState definition
    ├── graph.py                  # Graph wiring and routing decisions
    ├── chains/
    │   ├── router.py
    │   ├── retrieval_grader.py
    │   ├── generation.py
    │   ├── hallucination_grader.py
    │   ├── answer_grader.py
    │   └── tests/tests_chains.py
    └── nodes/
        ├── retrieve.py
        ├── grade_documents.py
        ├── generate.py
        └── web_search.py
```

The local `.chroma/` directory is created when the vector store is opened. It is ignored by Git.

## Requirements

- Python 3.13 or later; Python 3.13 is the development version recorded locally.
- `uv` installed and available in your terminal.
- An OpenAI API key with access to a chat model that supports structured outputs and to the embedding model.
- A Tavily API key.
- Internet access for ingestion, embeddings, model requests, and web search.

The application uses `text-embedding-3-small` for embeddings. All chat chains use `OPENAI_MODEL`. The existing code default is `gpt-6.2-sol`; **set this to a valid OpenAI API model ID available to your account**. A model label shown in a coding application does not establish availability through your API account.

## Setup

Run commands from the repository root so `.env` and `.chroma/` resolve consistently.

### 1. Clone and install dependencies

Replace `YOUR_USERNAME` with your GitHub username and adjust the repository name if needed.

```bash
git clone https://github.com/YOUR_USERNAME/adaptive-agentic-rag.git
cd adaptive-agentic-rag
uv sync --locked
```

### 2. Configure environment variables

PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Edit `.env` and replace the placeholder keys. Set `OPENAI_MODEL` to your chosen model ID.

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes | Chat model requests and embeddings |
| `TAVILY_API_KEY` | Yes | Web search |
| `OPENAI_MODEL` | Recommended | Shared chat model; otherwise uses the code default |
| `LANGSMITH_TRACING` | No | Optional tracing; the template sets it to `false` |
| `LANGSMITH_API_KEY` | Only for tracing | Authentication for optional LangSmith tracing |
| `LANGSMITH_PROJECT` | No | Optional tracing project name |

The current article loader uses local Unstructured parsing, so this workflow does not require an Unstructured API key. Optional tracing sends execution data to the tracing service when enabled.

`.env.example` contains placeholders and belongs in Git. `.env` and other `.env.*` files are ignored, with an explicit exception for `.env.example`. Never put real credentials in the example file.

### 3. Build the knowledge base

```bash
uv run python ingestion.py
```

This loads three Lilian Weng articles, splits their text into chunks of up to 250 tokens with no overlap, embeds the chunks, and stores them in the `rag-chroma` collection under `.chroma/`.

The sources are:

- [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
- [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/)
- [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/)

Ingestion skips a collection that already contains documents to avoid adding duplicates on each run. To rebuild after changing sources, chunking, or the embedding model, stop the application, remove or move your local `.chroma/` directory, and run ingestion again. A partially completed ingestion may also need a rebuild. Source articles and generated embeddings are not bundled with this repository.

### 4. Run the application

```bash
uv run python main.py
```

The default question is `agent memory?`. Change the `question` value in `main.py` to try another query, for example `What is chain-of-thought prompting?` or a question outside the indexed topics to exercise web search.

The terminal prints workflow decisions followed by the final state dictionary. The answer is in the `generation` field; `documents` contains the retrieved or searched evidence. There is currently no command-line question flag.

For reuse from Python, load `.env` before importing the graph and initialize the complete state:

```python
from dotenv import load_dotenv

load_dotenv()

from graph.graph import app
from graph.state import GraphState

initial_state: GraphState = {
    "question": "What is agent memory?",
    "generation": "",
    "web_search": False,
    "documents": [],
}

result = app.invoke(initial_state, config={"recursion_limit": 25})
print(result["generation"])
```

The recursion limit bounds graph execution; it does not guarantee that an acceptable answer will be found. If the limit is reached, LangGraph raises an error rather than returning a completed answer.

### 5. Inspect the graph

```bash
uv run python -m graph.graph
```

This prints Mermaid source for the compiled graph. Importing the graph does not download or render a PNG. You can render the Mermaid text with a compatible editor or viewer.

## Testing

The existing tests are **live integration tests**. They require valid API credentials, a populated Chroma collection with at least two returned documents, and network access. They consume API usage and their grading results can vary.

Run the file explicitly because its filename is `tests_chains.py`:

```bash
uv run python -m pytest graph/chains/tests/tests_chains.py -v
```

The tests check whether the retrieval grader accepts a relevant document and rejects it for an unrelated question. They do not establish end-to-end accuracy or provide a benchmark score.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Empty retrieval results or test index errors | Run ingestion first and use the same repository working directory. |
| Model not found or structured output errors | Set `OPENAI_MODEL` to an API model available to your account that supports structured outputs. |
| Authentication errors | Replace placeholders in `.env` and check both service keys. Existing process environment variables take precedence over `.env`. |
| HTML parsing or tokenizer resource errors | Check the source URL, network connection, and the resource named by the loader error. Unstructured may need additional local parsing resources. |
| `GraphRecursionError` | The grading loop did not reach an acceptable answer within the step limit. Inspect the documents and question before increasing the limit. |
| Pylance cannot resolve local imports | Open the repository root in VS Code, select `.venv` as the Python interpreter, and run `uv sync --locked`. |

## Current limitations

- Routing is based on a fixed topic description; update `graph/chains/router.py` when changing the knowledge base.
- Grounding and relevance checks use LLM judgments and can be wrong.
- There are no formal accuracy, latency, or cost benchmarks.
- Multiple grading calls, retries, embeddings, and searches can consume paid API usage.
- Retrieved pages are external content; the project does not implement prompt-injection defenses.
- The application does not yet add explicit source citations to its generated answer.
- Ingestion and model clients use a single local configuration; this is not a multi-user deployment.

## Before publishing

Commit source files, this README, `.env.example`, `.gitignore`, `pyproject.toml`, and `uv.lock`. Local secrets, the virtual environment, Chroma data, caches, and generated graph images should stay untracked.

You can verify the ignore rules without displaying credentials:

```bash
git check-ignore .env .env.local .chroma/example .venv/example graph.png
git status --short
```

This repository does not currently include a license. Add a license if you intend to grant reuse rights; the source articles remain subject to their authors' terms.
