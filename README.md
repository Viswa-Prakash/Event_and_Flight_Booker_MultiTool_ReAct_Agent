#  Event & Flight Booker ReAct Agent

This is an interactive, multi-tool AI assistant that helps you:
- Book flights (find best deals)
- Discover upcoming events, concerts, or festivals
- Find top-rated bars, restaurants, or live music venues in any city
- Convert currencies
- Perform travel-related calculations

It’s built with [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), and [Streamlit](https://streamlit.io/) using the ReAct agent workflow, and leverages multiple real-world APIs.

---

##  Features

- **ReAct Reasoning:** Breaks user questions into subtasks and invokes best tools step by step
- **Multi-tool orchestration:**  
  - Flight search: Google, DuckDuckGo, SerpAPI, Tavily
  - Venue/event search: DuckDuckGo, Tavily, Yelp, SerpAPI
  - Currency conversion: Alpha Vantage
  - Python calculations: LangChain Python REPL
- **Designed for real-world travel help:**  
  Finds flights, events, currency rates, and more — all in one user query
- **Final Answer Synthesis:**  
  Only the last message is shown, always prefixed by `Final answer:`, with a clear and actionable response

---

##  Installation

   ```bash
1. **Clone this repo:**  
   ```bash
   git clone https://github.com/Viswa-Prakash/Event_and_Flight_Booker_MultiTool_ReAct_Agent.git
   cd Event_and_Flight_Booker_MultiTool_ReAct_Agent

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt

3. **Set up API keys:**
   ```bash
    OpenAI API Key
    SERPAPI Key
    Tavily API Key
    Alpha Vantage API Key


4. **Run the agent:**
   ```bash
   streamlit run app.py
   
---

##  Usage

1. Open the Streamlit app in your browser.

2. Ask your event/travel question!
    - Book me a cheap flight from LA to Tokyo. Find two cool concerts next month.
    - Convert a ¥10,000 event ticket price to USD.
