import os
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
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
# STEP 2: CREATE 3 AGENTS
# ─────────────────────────────────────────
researcher = AssistantAgent(
    name="Researcher",
    system_message="You are a researcher. Research the given topic and share key findings.",
    model_client=model_client
)

analyst = AssistantAgent(
    name="Analyst",
    system_message="You are an analyst. Analyze the researcher's findings and provide insights.",
    model_client=model_client
)

writer = AssistantAgent(
    name="Writer",
    system_message="You are a writer. Take the analyst's insights and write a short professional report.",
    model_client=model_client
)

# ─────────────────────────────────────────
# STEP 3: CREATE GROUP CHAT
# Agents take turns: Researcher → Analyst → Writer
# ─────────────────────────────────────────
async def main():
    team = RoundRobinGroupChat(
        [researcher, analyst, writer],
        max_turns=3  # Each agent gets 1 turn
    )
    
    result = await team.run(task="Discuss the future of AI in Pakistan")
    
    for message in result.messages:
        print(f"\n[{message.source}]:")
        print(message.content)
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())