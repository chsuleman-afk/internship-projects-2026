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
    complexity: str  # "simple" or "complex"
    research: str
    analysis: str
    report: str

# ─────────────────────────────────────────
# STEP 3: DEFINE NODES
# ─────────────────────────────────────────
def research_node(state: State):
    print("\n🔍 Research Node is running...")
    response = llm.invoke(f"Research this topic briefly: {state['topic']}")
    return {"research": response.content}

def complexity_checker(state: State):
    print("\n🤔 Checking complexity...")
    response = llm.invoke(f"""Is this topic simple or complex?
Topic: {state['topic']}
Reply with only one word: 'simple' or 'complex'""")
    complexity = response.content.strip().lower()
    print(f"Complexity: {complexity}")
    return {"complexity": complexity}

def analysis_node(state: State):
    print("\n📊 Analysis Node is running (complex topic)...")
    response = llm.invoke(f"Provide deep analysis of this research:\n{state['research']}")
    return {"analysis": response.content}

def writer_node(state: State):
    print("\n✍️ Writer Node is running...")
    # Use analysis if available, otherwise use research directly
    content = state["analysis"] if state["analysis"] else state["research"]
    response = llm.invoke(f"Write a professional report based on this:\n{content}")
    return {"report": response.content}

# ─────────────────────────────────────────
# STEP 4: CONDITIONAL EDGE FUNCTION
# Decides which node to go to next
# ─────────────────────────────────────────
def decide_next_node(state: State):
    if "complex" in state["complexity"]:
        print("\n🔀 Complex topic → going to Analysis Node")
        return "analysis_node"
    else:
        print("\n🔀 Simple topic → going directly to Writer Node")
        return "writer_node"

# ─────────────────────────────────────────
# STEP 5: BUILD THE GRAPH
# ─────────────────────────────────────────
graph = StateGraph(State)

# Add nodes
graph.add_node("research_node", research_node)
graph.add_node("complexity_checker", complexity_checker)
graph.add_node("analysis_node", analysis_node)
graph.add_node("writer_node", writer_node)

# Add edges
graph.set_entry_point("research_node")
graph.add_edge("research_node", "complexity_checker")

# Conditional edge — decides next node based on complexity
graph.add_conditional_edges(
    "complexity_checker",
    decide_next_node,
    {
        "analysis_node": "analysis_node",
        "writer_node": "writer_node"
    }
)

graph.add_edge("analysis_node", "writer_node")
graph.add_edge("writer_node", END)

# Compile
app = graph.compile()

# ─────────────────────────────────────────
# STEP 6: RUN THE WORKFLOW
# ─────────────────────────────────────────
topic = input("Enter a topic: ")

result = app.invoke({
    "topic": topic,
    "complexity": "",
    "research": "",
    "analysis": "",
    "report": ""
})

print("\n📄 FINAL REPORT:")
print("=" * 50)
print(result["report"])