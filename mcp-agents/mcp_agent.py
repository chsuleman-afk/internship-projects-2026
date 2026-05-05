from groq import Groq
from dotenv import load_dotenv
import json
import os
import datetime

load_dotenv()

# ─────────────────────────────────────────
# STEP 1: CONNECT TO GROQ
# ─────────────────────────────────────────
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────
# STEP 2: DEFINE MCP TOOLS LOCALLY
# ─────────────────────────────────────────
def calculator(expression: str) -> str:
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Error: Invalid math expression"

def get_weather(city: str) -> str:
    weather_data = {
        "lahore": "35°C, Sunny",
        "karachi": "32°C, Humid",
        "islamabad": "28°C, Cloudy",
        "peshawar": "30°C, Windy",
        "sahiwal": "36°C, Sunny"
    }
    city_lower = city.lower()
    if city_lower in weather_data:
        return f"Weather in {city}: {weather_data[city_lower]}"
    return f"Weather data not available for {city}"

def get_datetime() -> str:
    now = datetime.datetime.now()
    return f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')}"

def word_counter(text: str) -> str:
    count = len(text.split())
    return f"Word count: {count} words"

# ─────────────────────────────────────────
# STEP 3: TOOL DEFINITIONS FOR GROQ
# ─────────────────────────────────────────
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate any math expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get current date and time",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "word_counter",
            "description": "Count words in a text",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"}
                },
                "required": ["text"]
            }
        }
    }
]

# ─────────────────────────────────────────
# STEP 4: RUN TOOL BASED ON NAME
# ─────────────────────────────────────────
def run_tool(tool_name: str, tool_args: dict) -> str:
    print(f"\n🔧 Using MCP tool: {tool_name}")
    if tool_name == "calculator":
        return calculator(tool_args["expression"])
    elif tool_name == "get_weather":
        return get_weather(tool_args["city"])
    elif tool_name == "get_datetime":
        return get_datetime()
    elif tool_name == "word_counter":
        return word_counter(tool_args["text"])
    return "Tool not found"

# ─────────────────────────────────────────
# STEP 5: AI AGENT
# ─────────────────────────────────────────
def run_agent(user_input):
    print(f"\n🤖 Agent received: {user_input}")

    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools."},
        {"role": "user", "content": user_input}
    ]

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    if response.choices[0].message.tool_calls:
        tool_call = response.choices[0].message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)

        # Call the tool
        tool_result = run_tool(tool_name, tool_args)
        print(f"✅ Tool Result: {tool_result}")

        messages.append(response.choices[0].message)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result
        })

        final_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tool_choice="auto"
        )
        return final_response.choices[0].message.content

    return response.choices[0].message.content

# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
while True:
    user_input = input("\nYou: ")
    result = run_agent(user_input)
    print(f"\n🤖 Agent: {result}")