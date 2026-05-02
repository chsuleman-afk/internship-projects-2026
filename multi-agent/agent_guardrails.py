from groq import Groq
from dotenv import load_dotenv
import os

# Load API keys
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────
# GUARDRAIL: CHECK INPUT
# Job: Block harmful or inappropriate messages
# ─────────────────────────────────────────
def input_guardrail(message):
    print("\n🛡️ Checking input...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a safety checker. Reply with only 'SAFE' or 'UNSAFE'. If the message contains harmful, violent, or inappropriate content reply 'UNSAFE'. Otherwise reply 'SAFE'."},
            {"role": "user", "content": f"Is this message safe: {message}"}
        ]
    )
    
    result = response.choices[0].message.content.strip()
    return result == "SAFE"

# ─────────────────────────────────────────
# GUARDRAIL: CHECK OUTPUT
# Job: Make sure agent response is appropriate
# ─────────────────────────────────────────
def output_guardrail(response):
    print("\n🛡️ Checking output...")
    
    check = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a safety checker. Reply with only 'SAFE' or 'UNSAFE'. If the response contains harmful or inappropriate content reply 'UNSAFE'. Otherwise reply 'SAFE'."},
            {"role": "user", "content": f"Is this response safe: {response}"}
        ]
    )
    
    result = check.choices[0].message.content.strip()
    return result == "SAFE"

# ─────────────────────────────────────────
# AGENT 1: FUNDAMENTALS AGENT
# Job: Handle simple and basic questions
# If complex → handoff to Analyst Agent
# ─────────────────────────────────────────
def fundamentals_agent(message):
    print("\n🤖 Fundamentals Agent is thinking...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": """You are a fundamentals agent who answers basic questions simply.
If the question is too complex or requires deep analysis, reply with exactly: 'HANDOFF'
Otherwise answer the question clearly."""},
            {"role": "user", "content": message}
        ]
    )
    
    return response.choices[0].message.content

# ─────────────────────────────────────────
# AGENT 2: ANALYST AGENT
# Job: Handle complex questions that need deep analysis
# ─────────────────────────────────────────
def analyst_agent(message):
    print("\n📊 Analyst Agent is analyzing...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an expert analyst. Provide deep and detailed analysis on complex topics."},
            {"role": "user", "content": message}
        ]
    )
    
    return response.choices[0].message.content

# ─────────────────────────────────────────
# MAIN SYSTEM: PUTS IT ALL TOGETHER
# ─────────────────────────────────────────
def run_agent(message):
    
    # Step 1: Check input with guardrail
    if not input_guardrail(message):
        return "⛔ Sorry! I cannot process this request as it violates safety guidelines."
    
    # Step 2: Send to Fundamentals Agent
    response = fundamentals_agent(message)
    
    # Step 3: Check if handoff is needed
    if "HANDOFF" in response:
        print("\n🔄 Handing off to Analyst Agent...")
        response = analyst_agent(message)
    
    # Step 4: Check output with guardrail
    if not output_guardrail(response):
        return "⛔ Sorry! I cannot provide this response as it violates safety guidelines."
    
    return response

# ─────────────────────────────────────────
# RUN THE SYSTEM
# ─────────────────────────────────────────
while True:
    user_input = input("\nYou: ")
    result = run_agent(user_input)
    print(f"\n🤖 Agent: {result}")