from dotenv import load_dotenv

load_dotenv()

from graph.graph import app
from graph.state import GraphState

if __name__ == "__main__":
    print("Hello Advanced RAG")
    initial_state: GraphState = {
        "question": "agent memory?",
        "generation": "",
        "web_search": False,
        "documents": [],
    }
    print(app.invoke(input=initial_state))
