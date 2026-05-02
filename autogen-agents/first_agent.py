import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from dotenv import load_dotenv

# Load API keys
load_dotenv()

# ─────────────────────────────────────────
# STEP 1: CONFIGURE GROQ MODEL (AutoGen 0.7.x style)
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
# STEP 2: CREATE ASSISTANT AGENT
# ─────────────────────────────────────────
assistant = AssistantAgent(
    name="Assistant",
    system_message="You are a helpful assistant. Answer questions clearly and concisely.",
    model_client=model_client
)

# ─────────────────────────────────────────
# STEP 3: CREATE USER PROXY AGENT
# ─────────────────────────────────────────
user_proxy = UserProxyAgent(
    name="User"
)

# ─────────────────────────────────────────
# STEP 4: START CONVERSATION
# ─────────────────────────────────────────
async def main():
    team = RoundRobinGroupChat([assistant, user_proxy], max_turns=1)
    result = await team.run(task="What is AutoGen framework and why is it useful?")
    for message in result.messages:
        print(f"[{message.source}]: {message.content}\n")

if __name__ == "__main__":
    asyncio.run(main())