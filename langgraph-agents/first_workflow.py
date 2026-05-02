from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict
import os

load_dotenv()

# ─────────────────────────────────────────
# STEP 1: CONFIGURE GROQ
# ─────────────────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# ─────────────────────────────────────────
# STEP 2: DEFINE STATE
# This is the notebook that travels between nodes
# ─────────────────────────────────────────
class State(TypedDict):
    topic: str
    research: str
    report: str

# ─────────────────────────────────────────
# STEP 3: DEFINE NODES
# Each node does one job
# ─────────────────────────────────────────
def research_node(state: State):
    print("\n🔍 Research Node is running...")
    
    response = llm.invoke(f"Research and summarize information about: {state['topic']}")
    
    return {"research": response.content}

def writer_node(state: State):
    print("\n✍️ Writer Node is running...")
    
    response = llm.invoke(f"Write a short professional report based on this research:\n{state['research']}")
    
    return {"report": response.content}

# ─────────────────────────────────────────
# STEP 4: BUILD THE GRAPH
# Connect nodes with edges
# ─────────────────────────────────────────
graph = StateGraph(State)

# Add nodes
graph.add_node("research_node", research_node)
graph.add_node("writer_node", writer_node)

# Add edges — define the flow
graph.set_entry_point("research_node")
graph.add_edge("research_node", "writer_node")
graph.add_edge("writer_node", END)

# Compile the graph
app = graph.compile()

# ─────────────────────────────────────────
# STEP 5: RUN THE WORKFLOW
# ─────────────────────────────────────────
topic = input("Enter a topic: ")

result = app.invoke({"topic": topic, "research": "", "report": ""})

print("\n📄 FINAL REPORT:")
print("=" * 50)
print(result["report"])