import streamlit as st
from streamlit_chat import message
from openai import OpenAI

# ----------------- PAGE CONFIG ----------------- #
st.set_page_config(page_title="MLOPs-3", layout="wide")

# ----------------- HEADER ----------------- #
st.title("MLOPs Assignment 3: RAG Deployment over Azure and Streamlit Community Cloud")

# ----------------- SIDEBAR ----------------- #
st.sidebar.subheader("Settings")

# API Key Input
st.sidebar.markdown("OpenAI")
api_key = st.sidebar.text_input(
    "Introduce your OpenAI API Key (https://platform.openai.com/)",
    type="password"
)

# Model Selection
model_choice = st.sidebar.selectbox(
    "Select a Model",
    ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"]
)

# RAG Sources
st.sidebar.markdown("RAG Sources")
uploaded_file = st.sidebar.file_uploader(
    "Upload a document",
    type=["pdf", "txt", "docx", "md"]
)

# ----------------- MAIN CHAT ----------------- #
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi there! How can I assist you today?"}
    ]

# User input box
user_input = st.chat_input("Say something...")

if user_input and api_key:
    st.session_state["messages"].append({"role": "user", "content": user_input})

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    try:
        # Call the new OpenAI v1 Chat API
        response = client.chat.completions.create(
            model=model_choice,
            messages=st.session_state["messages"]
        )
        assistant_reply = response.choices[0].message.content
    except Exception as e:
        assistant_reply = f"Error: {str(e)}"

    st.session_state["messages"].append({"role": "assistant", "content": assistant_reply})

# Render chat history
for i, msg in enumerate(st.session_state["messages"]):
    if msg["role"] == "user":
        message(msg["content"], is_user=True, key=f"user_{i}")
    else:
        message(msg["content"], key=f"bot_{i}")
