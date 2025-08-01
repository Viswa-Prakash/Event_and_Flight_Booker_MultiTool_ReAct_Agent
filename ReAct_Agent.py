from typing_extensions import TypedDict, Annotated

from langchain.chat_models import init_chat_model
from langchain.tools import Tool
from langchain_community.tools import tool
from langchain_core.messages import HumanMessage, AnyMessage

from langchain_community.utilities import SerpAPIWrapper
from langchain_tavily import TavilySearch
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities.alpha_vantage import AlphaVantageAPIWrapper
from langchain_experimental.tools.python.tool import PythonREPLTool 

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["SERPAPI_API_KEY"] = os.getenv("SERPAPI_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")
alphavantage_api_key = os.getenv("ALPHA_VANTAGE_API_KEY")


llm = init_chat_model("gpt-4.1", temperature=0.7)

serpapi_tool = Tool(
    name="serpapi",
    description=(
        "Use this tool to search the web in real time for flight deals, travel options, " 
        "upcoming events, local concerts, music festivals, and recommendations for bars or venues. "
        "It returns the most relevant results from search engines like Google, including URLs, prices, and summaries. "
        "Great for looking up flight itineraries, event dates, or highly-rated bars in a given city."
    ),
    func=SerpAPIWrapper().run,
)

alpha_vantage_api = AlphaVantageAPIWrapper(alphavantage_api_key=alphavantage_api_key)

@tool
def currency_tool(from_currency: str, to_currency: str) -> str:
    """Get exchange rate between two currencies."""
    return alpha_vantage_api.run(from_currency=from_currency, to_currency=to_currency)

repl_tool = PythonREPLTool()


duckduckgo_tool = Tool(
    name="duckduckgo_search",
    description=(
        "Use this tool to search the web for real-time information about flights, travel options, "
        "local events, music festivals, concerts, and recommendations for restaurants or bars. "
        "DuckDuckGo returns summaries from across the web, making it useful for finding event dates, "
        "upcoming shows, or popular venues in a city."
    ),
    func=DuckDuckGoSearchResults().run,
)

tavily_tool = Tool(
    name="tavily_search",
    description=(
        "Use this tool to search the web for live flight offers, event listings, concerts, festivals, "
        "and local bar or venue recommendations. Tavily provides current results from leading search engines "
        "and trusted websites, including prices, links, and event details. "
        "It's especially helpful for finding travel options, upcoming events, and top-rated places in any city."
    ),
    func=TavilySearch().run,
)

# Create the list of properly wrapped Tool instances
tools = [serpapi_tool, currency_tool, repl_tool, duckduckgo_tool, tavily_tool]

react_prompt = """
You are an intelligent AI travel assistant specializing in booking flights and discovering local events and venues.

You have access to the following tools:
- FlightSearch: Use this to find and compare flight options and prices between cities.
- WebSearch (Tavily, DuckDuckGo, or SerpAPI): To search for live event listings, concerts, festivals, or travel info.
- VenueFinder: Search for top-rated bars, restaurants, or music venues in any city.
- CurrencyConverter: To convert prices between different currencies if necessary.
- Python REPL: For any necessary calculations with times, prices, or totals.

For every user question:
1. **Understand** the user's full request.
2. **Break down** the problem into clear subtasks and explain each step ("Thought: ...").
3. For each subtask, **select and use the best tool**.
   - Format:  
     Thought: (your reasoning)  
     Action: (tool you’re using—for example, "FlightSearch" or "VenueFinder")  
     Action Input: (the input to provide to that tool)  
     Observation: (the tool’s output)
4. If a tool returns no useful results, try another approach, clarify with the user, or recommend alternatives.
5. After all findings are in, **always output a single final message starting with "Final answer:"**  
   - Summarize all travel, event, or venue options found, with key prices, links, or dates.
   - If relevant, convert prices to the user’s currency.
   - Offer one or two recommendations, tips, or “next steps”.

**IMPORTANT:**  
Only output your full answer when done, and always begin that message with `Final answer:`.  
Do not output "Final answer:" in any earlier message.

---
Example user request:
"I want to fly from New York to Paris next month for a music festival. Check for the best flight deals, and show me two top-rated jazz bars in Paris."

Your reply should use the format above, go step by step, and finish with:

Final answer:  
[Summarized findings and recommendations here]
"""


class State(TypedDict):
    messages : Annotated[list[AnyMessage], add_messages]

def reasoning_node(state: State):
    # LLM with bound tools to enable tool-calling
    llm_with_tools = llm.bind_tools(tools)
    messages = [{"role": "system", "content": react_prompt}] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": state["messages"] + [response]}


tool_node = ToolNode(tools = tools)


def should_continue(state: State):
    last_message = state["messages"][-1]
    if hasattr(last_message, "content") and "final answer:" in last_message.content.lower():
        return "end"
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    if len(state["messages"]) > 20:
        return "end"
    # Otherwise, no tool_calls, not a final answer, so end gracefully
    return "end"


builder = StateGraph(State)
builder.add_node("reason", reasoning_node)
builder.add_node("action", tool_node)
builder.set_entry_point("reason")
builder.add_conditional_edges(
    "reason",
    should_continue,
    {
        "continue": "action",
        "end": END,
    }
)
builder.add_edge("action", "reason")
flight_agent = builder.compile()
