import os
import sys
from typing import TypedDict, Annotated

import streamlit as st
from dotenv import load_dotenv
from langgraph.graph import add_messages, StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

# ------------------------------------------------------------------ #
# Page setup
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ #
# Styling
# ------------------------------------------------------------------ #
st.markdown(
    """
<style>
    .block-container {padding-top: 1.5rem; max-width: 900px;}

    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        padding: 1.6rem 2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 {margin: 0; font-size: 2rem; font-weight: 800; color: white;}
    .hero p  {margin: .3rem 0 0 0; opacity: .92; font-size: 1rem;}

    .pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: .75rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .pill-academic {background: #e0e7ff; color: #3730a3;}
    .pill-fee      {background: #dcfce7; color: #166534;}
    .pill-general  {background: #fef3c7; color: #92400e;}

    .prog-card {
        background: rgba(124, 58, 237, .10);
        border: 1px solid rgba(124, 58, 237, .35);
        padding: .8rem 1rem;
        border-radius: 12px;
        margin-bottom: .6rem;
    }
    .prog-card b {font-size: 1.05rem;}

    div[data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: .6rem .9rem;
    }
    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(124, 58, 237, .45);
        transition: all .15s ease;
    }
    .stButton > button:hover {
        border-color: #7c3aed;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(124, 58, 237, .25);
    }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ #
# Backend (your original logic, cached so it loads only once)
# ------------------------------------------------------------------ #
class State(TypedDict, total=False):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


@st.cache_resource(show_spinner="📚 Reading college documents… (first run only)")
def load_backend():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    def build_retriever(pdf_path: str):
        if not os.path.isfile(pdf_path):
            raise FileNotFoundError(f"Required PDF not found: {pdf_path}")
        documents = PyPDFLoader(pdf_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
        store = InMemoryVectorStore.from_documents(chunks, embeddings)
        return store.as_retriever(search_kwargs={"k": 4})

    academic_retriever = build_retriever(os.path.join(BASE_DIR, "academics_paper.pdf"))
    fee_retriever = build_retriever(os.path.join(BASE_DIR, "fee_structure.pdf"))

    api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", None)
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.4, api_key=api_key)

    def classifier_node(state: State) -> dict:
        last_message = state["messages"][-1].content
        prompt = (
            "Classify the following student query into exactly one category: "
            "'academic', 'fee', or 'general'.\n\n"
            "Use 'academic' for questions about attendance, exams, grading, credits, "
            "promotion, course structure, summer training, or degree requirements.\n"
            "Use 'fee' for questions about tuition, payment, refund, late charges, "
            "scholarships, or any money-related topic.\n"
            "Use 'general' for greetings, casual talk, or anything not related to "
            "the college rules or fee.\n\n"
            f"Query: {last_message}\n\n"
            "Return only one word: academic, fee, or general."
        )
        category = llm.invoke(prompt).content.strip().lower()
        if "academic" in category:
            return {"query_type": "academic"}
        if "fee" in category:
            return {"query_type": "fee"}
        return {"query_type": "general"}

    def academic_rag_node(state: State) -> dict:
        docs = academic_retriever.invoke(state["messages"][-1].content)
        return {"retrieved_context": "\n\n".join(d.page_content for d in docs)}

    def fee_rag_node(state: State) -> dict:
        docs = fee_retriever.invoke(state["messages"][-1].content)
        return {"retrieved_context": "\n\n".join(d.page_content for d in docs)}

    def general_node(state: State) -> dict:
        return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}

    def response_node(state: State) -> dict:
        query = state["messages"][-1].content
        programme = state.get("programme", "Unknown")
        context = state["retrieved_context"]

        if context == "NO_RETRIEVAL_NEEDED":
            prompt = (
                f"You are a friendly college assistant talking to a {programme} student. "
                f"Answer this question using your own general knowledge:\n\n{query}"
            )
        else:
            prompt = (
                f"You are a college assistant helping a {programme} student. "
                f"Use the following context from the official college documents to answer "
                f"the question accurately. If the context mentions specific figures for "
                f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {query}\n\n"
                f"Give a clear, friendly, and precise answer."
            )
        response = llm.invoke(prompt)
        return {"messages": [("ai", response.content.strip())]}

    def route_query(state: State):
        return {"academic": "academic_rag", "fee": "fee_rag"}.get(
            state["query_type"], "general"
        )

    graph = StateGraph(State)
    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", route_query)
    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")
    graph.add_edge("response", END)
    return graph.compile()


# ------------------------------------------------------------------ #
# Constants
# ------------------------------------------------------------------ #
PROGRAMMES = ["BCA", "BBA", "B.Com (H)"]
PROGRAMME_ICONS = {"BCA": "💻", "BBA": "📊", "B.Com (H)": "🧾"}

SUGGESTIONS = [
    "📅 What is the minimum attendance required?",
    "📝 How does the grading system work?",
    "💰 What is the tuition fee structure?",
    "⏰ Are there late payment charges?",
    "🎓 What are the promotion criteria?",
    "🏖️ Is summer training compulsory?",
]

PILL = {
    "academic": ("📚 Academic Rules", "pill-academic"),
    "fee": ("💰 Fee Structure", "pill-fee"),
    "general": ("💬 General", "pill-general"),
}

# ------------------------------------------------------------------ #
# Session state
# ------------------------------------------------------------------ #
if "chat" not in st.session_state:
    st.session_state.chat = []
if "pending" not in st.session_state:
    st.session_state.pending = None
if "programme" not in st.session_state:
    st.session_state.programme = "BCA"

# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
with st.sidebar:
    st.markdown("## 🎓 College Assistant")
    st.caption("Ask about academics, fees and more.")
    st.divider()

    st.markdown("**Your programme**")
    st.session_state.programme = st.radio(
        "Programme",
        PROGRAMMES,
        index=PROGRAMMES.index(st.session_state.programme),
        format_func=lambda p: f"{PROGRAMME_ICONS[p]}  {p}",
        label_visibility="collapsed",
    )
    st.markdown(
        f"<div class='prog-card'>Answers are tailored for<br>"
        f"<b>{PROGRAMME_ICONS[st.session_state.programme]} {st.session_state.programme}</b></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

    st.divider()
    n_q = sum(1 for m in st.session_state.chat if m["role"] == "user")
    st.metric("Questions asked", n_q)
    st.caption("Powered by LangGraph · Groq · RAG over your college PDFs")

# ------------------------------------------------------------------ #
# Header
# ------------------------------------------------------------------ #
st.markdown(
    f"""
<div class="hero">
    <h1>🎓 College Guidance Assistant</h1>
    <p>Hi there, {st.session_state.programme} student! Ask me anything about
    attendance, exams, grading, fees, scholarships and more.</p>
</div>
""",
    unsafe_allow_html=True,
)

try:
    backend = load_backend()
except Exception as e:
    st.error(f"Could not start the assistant: {e}")
    st.info(
        "Make sure `academics_paper.pdf` and `fee_structure.pdf` are in the same "
        "folder as this file, and that `GROQ_API_KEY` is set in your `.env`."
    )
    st.stop()

# ------------------------------------------------------------------ #
# Suggestion chips (only on an empty chat)
# ------------------------------------------------------------------ #
if not st.session_state.chat:
    st.markdown("#### 💡 Try asking")
    cols = st.columns(2)
    for i, s in enumerate(SUGGESTIONS):
        if cols[i % 2].button(s, key=f"sug_{i}", use_container_width=True):
            # strip the leading emoji
            st.session_state.pending = s.split(" ", 1)[1]
            st.rerun()

# ------------------------------------------------------------------ #
# Render history
# ------------------------------------------------------------------ #
for m in st.session_state.chat:
    avatar = "🧑‍🎓" if m["role"] == "user" else "🤖"
    with st.chat_message(m["role"], avatar=avatar):
        if m["role"] == "assistant" and m.get("category"):
            label, css = PILL[m["category"]]
            st.markdown(
                f"<span class='pill {css}'>{label}</span>", unsafe_allow_html=True
            )
        st.markdown(m["content"])
        ctx = m.get("context")
        if ctx and ctx != "NO_RETRIEVAL_NEEDED":
            with st.expander("📄 View source passages from college documents"):
                st.text(ctx)

# ------------------------------------------------------------------ #
# Input handling
# ------------------------------------------------------------------ #
typed = st.chat_input("Type your question here…")
user_query = typed or st.session_state.pending
st.session_state.pending = None

if user_query:
    st.session_state.chat.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching college documents…"):
            try:
                result = backend.invoke(
                    {
                        "programme": st.session_state.programme,
                        "messages": [("human", user_query)],
                    }
                )
                answer = result["messages"][-1].content
                category = result.get("query_type", "general")
                context = result.get("retrieved_context")
            except Exception as e:
                answer = f"⚠️ Something went wrong: `{e}`"
                category, context = None, None

        if category:
            label, css = PILL[category]
            st.markdown(
                f"<span class='pill {css}'>{label}</span>", unsafe_allow_html=True
            )
        st.markdown(answer)
        if context and context != "NO_RETRIEVAL_NEEDED":
            with st.expander("📄 View source passages from college documents"):
                st.text(context)

    st.session_state.chat.append(
        {
            "role": "assistant",
            "content": answer,
            "category": category,
            "context": context,
        }
    )
    st.rerun()