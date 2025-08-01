import streamlit as st
from langchain_core.messages import HumanMessage
from ReAct_Agent import flight_agent

# Flight and Event Booker Agent
st.set_page_config(page_title="Flight and Event Booker Agent", page_icon=":airplane:")

st.title("Event and Flight Booker MultiTool ReAct Agent")

st.markdown("""
I'm planning a trip from Los Angeles to Tokyo next month for a tech conference.
Can you find me the best flight deals?
Also, recommend two jazz bars or live music venues near Shibuya,
and tell me the expected weather during my stay.
""")

with st.form("query_form"):
    user_query = st.text_area("Your medical question:", height=60)
    submitted = st.form_submit_button("Ask Agent")

if submitted and user_query.strip():
    with st.spinner("Agent is analyzing..."):
        output = flight_agent.invoke({"messages": [HumanMessage(content=user_query)]})
        # Show **only the last agent message** (the Final Answer)
        final_message = None
        for msg in reversed(output["messages"]):
            content = getattr(msg, "content", "")
            if "final answer" in content.lower():
                final_message = content
                break
        if not final_message:
            # fallback: just show last assistant/system message
            last = output["messages"][-1]
            final_message = getattr(last, "content", str(last))
        st.markdown("**Here’s a clear summary of your requests and answers:**\n\n" + final_message)
