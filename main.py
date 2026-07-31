from dotenv import load_dotenv

from typing import List

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
# from langchain_ollama import ChatOllama

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

from langchain_tavily import TavilySearch



# from tavily import TavilyClient

# tavily = TavilyClient(api_key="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")  # Replace with your Tavily API key



load_dotenv()  # Load environment variables from .env file

class Source(BaseModel):
    """Schema for a source used by the agent."""
    
    url: str = Field(description="The URL of the source")
    
class AgentResponse(BaseModel):    
    """Schema for the agent's response."""
    
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="A list of sources used by the agent")
    

# @tool
# def search(query: str) -> str:
#     """
#     Tools that searches over internet 
#     Args:
#         query: The query to search for
#     Returns:
#         The search results.
#     """
    
#     print(f"Searching for: {query}")
#     # return "Toyo weather is sunny."
#     return tavily.search(query=query, num_results=3)

# llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash"
)
# tools = [search]
tools = [TavilySearch(num_results=3)]  # Use TavilySearch tool with 3 results
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse
)


def main():
    print("Hello from langchain-agentic-course!")
    
    result = agent.invoke({
    "messages": [
        # HumanMessage(content="What is the weather in Tokyo?")
        HumanMessage(content="search for 3 job postings for ai engineer using langchain in india on linkedin and list their details")
    ]
})
    print(f"Agent result: {result}")
    # print(f"Agent result: {result.messages[-1].content}")
    
    
    
    
    

if __name__ == "__main__":
    main()
