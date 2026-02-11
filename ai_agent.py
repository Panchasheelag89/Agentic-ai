from dotenv import load_dotenv
load_dotenv()

import os

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if GROQ_API_KEY is None:
    print("Variable not found in environment")
elif GROQ_API_KEY == "":
    print("Variable exists but is empty")
else:
    print(f"Variable loaded: {GROQ_API_KEY[:10]}...")

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
if TAVILY_API_KEY is None:
    print("Variable not found in environment")
elif TAVILY_API_KEY == "":
    print("Variable exists but is empty")
else:
    print(f"Variable loaded: {TAVILY_API_KEY[:10]}...")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if OPENAI_API_KEY is None:
    print("Variable not found in environment")
elif OPENAI_API_KEY == "":
    print("Variable exists but is empty")
else:
    print(f"Variable loaded: {OPENAI_API_KEY[:10]}...")

# Step2: Setup LLM & Tools
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults

openai_llm = ChatOpenAI(model="gpt-4o-mini")
groq_llm = ChatGroq(model="llama-3.3-70b-versatile")
search_tool = TavilySearchResults(max_results=2)

# Step3: Setup AI Agent
from langgraph.prebuilt import create_react_agent
from langchain_core.messages.ai import AIMessage

system_prompt = "Act as an AI chatbot who is smart and friendly"

def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):

    if provider == "Groq":
        llm = ChatGroq(model=llm_id)
    elif provider == "OpenAI":
        llm = ChatOpenAI(model=llm_id)

    tools = [TavilySearchResults(max_results=2)] if allow_search else []

    agent = create_react_agent(
        model=llm,
        tools=tools,
    )

    state = {"messages": query}
    response = agent.invoke(state)

    print(response)  # for checking first step

    messages = response.get("messages")
    ai_messages = [message.content for message in messages if isinstance(message, AIMessage)]

    print(ai_messages[-1])

    return ai_messages[-1]
