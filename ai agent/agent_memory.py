from groq import Groq
from dotenv import load_dotenv
import os

# Load keys from .env file
load_dotenv()

# Connect to Groq
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Our notebook
messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

# Chat loop
while True:
    user_input = input("You: ")
    
    messages.append({"role": "user", "content": user_input})
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    
    agent_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": agent_reply})
    print(f"Agent: {agent_reply}\n")