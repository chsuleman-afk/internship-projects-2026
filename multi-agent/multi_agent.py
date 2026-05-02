from groq import Groq
from dotenv import load_dotenv
import os

# Load API keys
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ─────────────────────────────────────────
# AGENT 1: RESEARCHER
# Job: Search internet and gather information
# ─────────────────────────────────────────
def researcher(topic):
    print("\n🔍 Researcher is searching...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a researcher. Gather and summarize detailed information about the given topic."},
            {"role": "user", "content": f"Research and summarize information about: {topic}"}
        ]
    )
    return response.choices[0].message.content
    
    # Ask Groq to summarize the search results
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a researcher. Summarize the given information clearly."},
            {"role": "user", "content": f"Summarize this information about {topic}:\n{raw_info}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# AGENT 2: ANALYST
# Job: Analyze research and find key points
# ─────────────────────────────────────────
def analyst(research):
    print("\n📊 Analyst is analyzing...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an analyst. Find the 3 most important key points from the given research."},
            {"role": "user", "content": f"Analyze this research and give 3 key points:\n{research}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# AGENT 3: WRITER
# Job: Write a proper report from analysis
# ─────────────────────────────────────────
def writer(analysis):
    print("\n✍️ Writer is writing report...")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a professional writer. Write a short and clear report based on the given key points."},
            {"role": "user", "content": f"Write a professional report based on these key points:\n{analysis}"}
        ]
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────
# MANAGER: COORDINATES ALL AGENTS
# Job: Give tasks to each agent in order
# ─────────────────────────────────────────
def manager(topic):
    print(f"\n🤖 Manager starting task: {topic}")
    
    # Step 1: Researcher gathers info
    research = researcher(topic)
    
    # Step 2: Analyst analyzes info
    analysis = analyst(research)
    
    # Step 3: Writer writes final report
    report = writer(analysis)
    
    return report

# ─────────────────────────────────────────
# RUN THE MULTI AGENT SYSTEM
# ─────────────────────────────────────────
topic = input("Enter a topic: ")
final_report = manager(topic)

print("\n📄 FINAL REPORT:")
print("="*50)
print(final_report)