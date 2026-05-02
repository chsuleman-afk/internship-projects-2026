from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator
import gradio as gr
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
# STEP 2: CREATE TOOLS
# ─────────────────────────────────────────
@tool
def calculator(expression: str) -> str:
    """Use this tool to calculate math expressions like 2+2 or 100*50"""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Error: Invalid math expression"

@tool
def weather_tool(city: str) -> str:
    """Use this tool to get weather information for a city"""
    weather_data = {
        "lahore": "35°C, Sunny",
        "karachi": "32°C, Humid",
        "islamabad": "28°C, Cloudy",
        "peshawar": "30°C, Windy"
    }
    city_lower = city.lower()
    if city_lower in weather_data:
        return f"Weather in {city}: {weather_data[city_lower]}"
    return f"Weather data not available for {city}"

@tool
def word_counter(text: str) -> str:
    """Use this tool to count words in a text"""
    count = len(text.split())
    return f"Word count: {count} words"

# ─────────────────────────────────────────
# STEP 3: SETUP LLM WITH TOOLS
# ─────────────────────────────────────────
tools = [calculator, weather_tool, word_counter]
llm_with_tools = llm.bind_tools(tools)

# ─────────────────────────────────────────
# STEP 4: DEFINE STATE
# ─────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, operator.add]

# ─────────────────────────────────────────
# STEP 5: DEFINE NODES
# ─────────────────────────────────────────
def agent_node(state: State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_use_tool(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool_node"
    return END

# ─────────────────────────────────────────
# STEP 6: BUILD GRAPH
# ─────────────────────────────────────────
graph = StateGraph(State)
graph.add_node("agent_node", agent_node)
graph.add_node("tool_node", ToolNode(tools))
graph.set_entry_point("agent_node")
graph.add_conditional_edges(
    "agent_node",
    should_use_tool,
    {"tool_node": "tool_node", END: END}
)
graph.add_edge("tool_node", "agent_node")
app = graph.compile()

# ─────────────────────────────────────────
# STEP 7: GRADIO FUNCTION
# This connects our agent to Gradio UI
# ─────────────────────────────────────────
def chat(user_message, history):
    result = app.invoke({"messages": [HumanMessage(content=user_message)]})
    return result["messages"][-1].content

# ─────────────────────────────────────────
# STEP 8: LAUNCH GRADIO UI
# ─────────────────────────────────────────
demo = gr.ChatInterface(
    fn=chat,
    title="🤖 AI Agent with Tools",
    description="Ask me anything! I can calculate, check weather, and count words.",
    examples=[
        "What is 1234 x 5678?",
        "What is weather in Lahore?",
        "Count words in: I love learning AI"
    ]
)

demo.launch()