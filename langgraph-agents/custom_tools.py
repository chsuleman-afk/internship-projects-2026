from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator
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
# STEP 2: CREATE CUSTOM TOOLS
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
    # Fake weather data for demo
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
# STEP 3: GIVE TOOLS TO LLM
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
    print("\n🤖 Agent is thinking...")
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ─────────────────────────────────────────
# STEP 6: CONDITIONAL EDGE
# Should agent use a tool or finish?
# ─────────────────────────────────────────
def should_use_tool(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print("\n🔧 Agent decided to use a tool!")
        return "tool_node"
    print("\n✅ Agent finished without tools!")
    return END

# ─────────────────────────────────────────
# STEP 7: BUILD THE GRAPH
# ─────────────────────────────────────────
graph = StateGraph(State)

# Add nodes
graph.add_node("agent_node", agent_node)
graph.add_node("tool_node", ToolNode(tools))

# Add edges
graph.set_entry_point("agent_node")
graph.add_conditional_edges(
    "agent_node",
    should_use_tool,
    {
        "tool_node": "tool_node",
        END: END
    }
)
graph.add_edge("tool_node", "agent_node")

# Compile
app = graph.compile()

# ─────────────────────────────────────────
# STEP 8: RUN THE WORKFLOW
# ─────────────────────────────────────────
from langchain_core.messages import HumanMessage

while True:
    user_input = input("\nYou: ")
    result = app.invoke({"messages": [HumanMessage(content=user_input)]})
    print(f"\n🤖 Agent: {result['messages'][-1].content}")