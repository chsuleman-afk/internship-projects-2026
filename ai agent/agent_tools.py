from groq import Groq
from tavily import TavilyClient
from dotenv import load_dotenv
import os

# Load keys from .env file
load_dotenv()

# Connect to both APIs
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Our notebook
messages = [
    {"role": "system", "content": "You are a helpful assistant. When you need real time information, search the web."}
]

# Chat loop
while True:
    user_input = input("You: ")
    
    messages.append({"role": "user", "content": user_input})
    
    # Search Tavily for real time info
    search_results = tavily.search(query=user_input)
    context = search_results["results"][0]["content"]
    
    messages.append({"role": "system", "content": f"Here is real time information: {context}"})
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    
    agent_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": agent_reply})
    print(f"Agent: {agent_reply}\n")