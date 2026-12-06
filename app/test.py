import os
import sys
import streamlit as st
import streamlit.components.v1 as components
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
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        max-width: 820px;
        padding-top: 2.5rem;
        padding-bottom: 5rem;
    }

    .hero-container {
        padding: 2.25rem 2rem;
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(99, 102, 241, 0.08) 0%, rgba(168, 85, 247, 0.04) 50%, rgba(128, 128, 128, 0.02) 100%);
        border: 1px solid rgba(128, 128, 128, 0.16);
        margin-bottom: 2rem;
        text-align: center;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.12);
        color: #6366f1;
        border: 1px solid rgba(99, 102, 241, 0.25);
        margin-bottom: 1rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }

    .hero-subtitle {
        font-size: 0.96rem;
        opacity: 0.72;
        max-width: 560px;
        margin: 0 auto;
        line-height: 1.5;
    }

    .section-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.55;
        margin-bottom: 0.75rem;
    }

    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.18);
        background: rgba(128, 128, 128, 0.03);
        padding: 0.85rem 1.1rem;
        font-size: 0.88rem;
        font-weight: 500;
        text-align: left;
        line-height: 1.45;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }

    .stButton > button:hover {
        border-color: #6366f1;
        background: rgba(99, 102, 241, 0.06);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px -6px rgba(99, 102, 241, 0.22);
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 0.9rem;
        border: 1px solid rgba(128, 128, 128, 0.14);
        background: rgba(128, 128, 128, 0.02);
    }

    .metric-card {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.16);
        background: rgba(128, 128, 128, 0.03);
        margin-bottom: 0.65rem;
    }

    .metric-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.83rem;
        padding: 0.25rem 0;
    }

    .metric-val {
        font-weight: 600;
        color: #6366f1;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Initializing retrieval and routing engine...")
def load_engine():
    from app.rag import router_engine
    return router_engine

engine = load_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

sample_questions = [
    "Tell me about the Battle of Haldighati.",
    "Who was Maharana Pratap and what was his legacy?",
    "Explain the historical significance of Chittorgarh Fort.",
    "What are the latest archaeological discoveries in India?"
]

selected_prompt = None

with st.sidebar:
    st.markdown("### Architecture")
    st.caption("Hybrid Retrieval (Qdrant + BM25), Cross-Encoder Reranking, Redis Cache, and Agentic Web Routing.")

    st.markdown("### Ragas Benchmark")
    st.markdown("""
        <div class="metric-card">
            <div class="metric-row"><span>Faithfulness</span><span class="metric-val">0.9853</span></div>
            <div class="metric-row"><span>Context Recall</span><span class="metric-val">1.0000</span></div>
            <div class="metric-row"><span>Answer Relevancy</span><span class="metric-val">0.9023</span></div>
            <div class="metric-row"><span>Context Precision</span><span class="metric-val">0.8884</span></div>
        </div>
    """, unsafe_allow_html=True)

    st.divider()
    if st.button("New Conversation", key="reset_chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages:
    st.markdown("""
        <div class="hero-container">
            <div class="status-pill">Agentic RAG + Live Web Search</div>
            <div class="hero-title">Indian History Research Assistant</div>
            <p class="hero-subtitle">Explore curated Mewar historical archives with hybrid retrieval or query broader topics through intelligent web routing.</p>
        </div>
        <div class="section-label">Suggested Queries</div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    for idx, q in enumerate(sample_questions):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(q, key=f"card_{idx}", use_container_width=True):
                selected_prompt = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a question about Indian history or general research...")
prompt = selected_prompt or user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    components.html("""
        <script>
            const main = window.parent.document.querySelector('section.main');
            if (main) {
                main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
                const observer = new MutationObserver(() => {
                    main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
                });
                observer.observe(main, { childList: true, subtree: true, characterData: true });
                setTimeout(() => observer.disconnect(), 15000);
            }
        </script>
    """, height=0)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Routing query and retrieving context..."):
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
