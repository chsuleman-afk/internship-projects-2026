import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────
# STEP 1: CONFIGURE GROQ MODEL
# ─────────────────────────────────────────
model_client = OpenAIChatCompletionClient(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    model_info=ModelInfo(
        vision=False,
        function_calling=True,
        json_output=True,
        family="unknown"
    )
)

# ─────────────────────────────────────────
# STEP 2: CREATE AGENTS
# ─────────────────────────────────────────
researcher = AssistantAgent(
    name="Researcher",
    system_message="You are a researcher. Research the given topic and share key findings briefly.",
    model_client=model_client
)

writer = AssistantAgent(
    name="Writer",
    system_message="You are a writer. Write a short report based on the conversation so far.",
    model_client=model_client
)

# Human agent — this is YOU jumping in!
human = UserProxyAgent(
    name="Human",
)

# ─────────────────────────────────────────
# STEP 3: GROUP CHAT WITH HUMAN
# Order: Researcher → Human → Writer
# ─────────────────────────────────────────
async def main():
    team = RoundRobinGroupChat(
        [researcher, human, writer],
        max_turns=3
    )
    
    result = await team.run(task="Discuss the future of AI in Pakistan")
    
    for message in result.messages:
        print(f"\n[{message.source}]:")
        print(message.content)
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())