from groq import Groq

# Step 1: Connect to Groq
client = Groq(api_key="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")

# Step 2: Our notebook - starts with system message only
messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

# Step 3: Chat loop - keeps conversation going
while True:
    # Get input from user
    user_input = input("You: ")
    
    # Add user message to notebook
    messages.append({"role": "user", "content": user_input})
    
    # Send whole notebook to Groq
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    
    # Get agent reply
    agent_reply = response.choices[0].message.content
    
    # Add agent reply to notebook too
    messages.append({"role": "assistant", "content": agent_reply})
    
    # Print agent reply
    print(f"Agent: {agent_reply}\n")