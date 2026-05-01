from groq import Groq

# Step 1: Connect to Groq
client = Groq(api_key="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")

# Step 2: Create our agent
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What did I ask before?"}
    ]
)

# Step 3: Print the response
print(response.choices[0].message.content)