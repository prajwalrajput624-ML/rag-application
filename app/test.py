import os
import sys
import streamlit as st
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
load_dotenv()

try:
    if len(st.secrets) > 0:
        for key, value in st.secrets.items():
            os.environ[key] = str(value)
except Exception:
    pass

st.set_page_config(
    page_title="History Research Assistant",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        max-width: 760px;
        padding-top: 3.5rem;
        padding-bottom: 5rem;
    }

    .header-wrap {
        text-align: center;
        margin-bottom: 2.25rem;
    }

    .header-title {
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        margin-bottom: 0.4rem;
    }

    .header-sub {
        font-size: 0.92rem;
        opacity: 0.65;
        margin: 0;
    }

    .stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        background-color: rgba(128, 128, 128, 0.04);
        padding: 0.75rem 1rem;
        font-size: 0.86rem;
        font-weight: 400;
        text-align: left;
        line-height: 1.4;
        transition: all 0.18s ease;
    }

    .stButton > button:hover {
        border-color: rgba(128, 128, 128, 0.45);
        background-color: rgba(128, 128, 128, 0.09);
    }

    [data-testid="stChatMessage"] {
        background-color: transparent;
        padding: 1rem 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.12);
    }

    [data-testid="stChatMessage"]:last-of-type {
        border-bottom: none;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading models...")
def load_engine():
    from app.rag import router_engine
    return router_engine

engine = load_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

sample_questions = [
    "Tell me about the Battle of Haldighati.",
    "Who was Maharana Pratap and what was his legacy?",
    "Explain the significance of Chittorgarh Fort.",
    "What are the latest archaeological discoveries in India?"
]

selected_prompt = None

with st.sidebar:
    st.markdown("#### System Info")
    st.caption("Hybrid Search (Qdrant + BM25), Cross-Encoder Reranking, and Web Search Routing.")
    st.divider()
    if st.button("New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages:
    st.markdown("""
        <div class="header-wrap">
            <div class="header-title">Indian History Research Assistant</div>
            <p class="header-sub">Grounded answers from Mewar historical archives and live web search.</p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    for idx, q in enumerate(sample_questions):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(q, key=f"prompt_{idx}", use_container_width=True):
                selected_prompt = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Message History Assistant...")
prompt = selected_prompt or user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response_obj = engine.query(prompt)

            if hasattr(response_obj, "response_gen"):
                full_response = st.write_stream(response_obj.response_gen)
            else:
                full_response = str(response_obj)
                st.markdown(full_response)
        except Exception as e:
            full_response = f"Error: {e}"
            st.error(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
