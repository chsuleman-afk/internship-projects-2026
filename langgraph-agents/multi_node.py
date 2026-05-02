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
# ─────────────────────────────────────────
class State(TypedDict):
    topic: str
    research: str
    analysis: str
    report: str
    summary: str

# ─────────────────────────────────────────
# STEP 3: DEFINE 4 NODES
# ─────────────────────────────────────────
def research_node(state: State):
    print("\n🔍 Research Node is running...")
    response = llm.invoke(f"Research and summarize information about: {state['topic']}")
    return {"research": response.content}

def analysis_node(state: State):
    print("\n📊 Analysis Node is running...")
    response = llm.invoke(f"Analyze this research and find 3 key insights:\n{state['research']}")
    return {"analysis": response.content}

def writer_node(state: State):
    print("\n✍️ Writer Node is running...")
    response = llm.invoke(f"Write a professional report based on this analysis:\n{state['analysis']}")
    return {"report": response.content}

def summary_node(state: State):
    print("\n📝 Summary Node is running...")
    response = llm.invoke(f"Summarize this report in 3 bullet points:\n{state['report']}")
    return {"summary": response.content}

# ─────────────────────────────────────────
# STEP 4: BUILD THE GRAPH
# ─────────────────────────────────────────
graph = StateGraph(State)

# Add all 4 nodes
graph.add_node("research_node", research_node)
graph.add_node("analysis_node", analysis_node)
graph.add_node("writer_node", writer_node)
graph.add_node("summary_node", summary_node)

# Connect nodes with edges
graph.set_entry_point("research_node")
graph.add_edge("research_node", "analysis_node")
graph.add_edge("analysis_node", "writer_node")
graph.add_edge("writer_node", "summary_node")
graph.add_edge("summary_node", END)

# Compile
app = graph.compile()

# ─────────────────────────────────────────
# STEP 5: RUN THE WORKFLOW
# ─────────────────────────────────────────
topic = input("Enter a topic: ")

result = app.invoke({
    "topic": topic,
    "research": "",
    "analysis": "",
    "report": "",
    "summary": ""
})

print("\n📄 FINAL REPORT:")
print("=" * 50)
print(result["report"])

print("\n📝 SUMMARY:")
print("=" * 50)
print(result["summary"])