from groq import Groq
from tavily import TavilyClient

# Step 1: Connect to both APIs
client = Groq(api_key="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")
tavily = TavilyClient(api_key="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")

# Step 2: Our notebook
messages = [
    {"role": "system", "content": "You are a helpful assistant. When you need real time information, search the web."}
]

# Step 3: Chat loop
while True:
    user_input = input("You: ")
    
    # Add user message to notebook
    messages.append({"role": "user", "content": user_input})
    
    # Step 4: Search Tavily for real time info
    search_results = tavily.search(query=user_input)
    
    # Step 5: Extract clean results
    context = search_results["results"][0]["content"]
    
    # Step 6: Add search results to notebook
    messages.append({"role": "system", "content": f"Here is real time information: {context}"})
    
    # Step 7: Send to Groq
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    
    # Step 8: Get and print reply
    agent_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": agent_reply})
    print(f"Agent: {agent_reply}\n")