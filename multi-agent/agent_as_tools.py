from groq import Groq
from dotenv import load_dotenv
import os

# Load API keys
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────
# TOOL 1: RESEARCH AGENT
# ─────────────────────────────────────────
def research_tool(topic):
    print("\n🔍 Research Tool is running...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a researcher. Gather and summarize information about the given topic."},
            {"role": "user", "content": f"Research this topic: {topic}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# TOOL 2: ANALYSIS AGENT
# ─────────────────────────────────────────
def analysis_tool(data):
    print("\n📊 Analysis Tool is running...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an analyst. Analyze the given data and provide key insights."},
            {"role": "user", "content": f"Analyze this data: {data}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# TOOL 3: WRITING AGENT
# ─────────────────────────────────────────
def writing_tool(content):
    print("\n✍️ Writing Tool is running...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a professional writer. Write a clear and concise report."},
            {"role": "user", "content": f"Write a report based on this: {content}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# MAIN AGENT: DECIDES WHICH TOOL TO USE
# ─────────────────────────────────────────
def main_agent(user_request):
    print(f"\n🤖 Main Agent received: {user_request}")
    
    # Step 1: Main agent decides what to do
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": """You are a smart agent with 3 tools available:
1. RESEARCH - use when user wants information about a topic
2. ANALYSIS - use when user wants data analyzed
3. REPORT - use when user wants a written report

Reply with only one word: RESEARCH, ANALYSIS, or REPORT based on what the user needs."""},
            {"role": "user", "content": user_request}
        ]
    )
    
    decision = response.choices[0].message.content.strip()
    print(f"\n🧠 Main Agent decided to use: {decision} tool")
    
    # Step 2: Call the right tool based on decision
    if "RESEARCH" in decision:
        result = research_tool(user_request)
    elif "ANALYSIS" in decision:
        result = analysis_tool(user_request)
    elif "REPORT" in decision:
        result = writing_tool(user_request)
    else:
        result = "I am not sure which tool to use for this request."
    
    return result

# ─────────────────────────────────────────
# RUN THE SYSTEM
# ─────────────────────────────────────────
while True:
    user_input = input("\nYou: ")
    result = main_agent(user_input)
    print(f"\n🤖 Final Answer: {result}")