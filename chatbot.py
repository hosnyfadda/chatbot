import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

documents = [
    "NASA was founded in 1958 to lead US space exploration.",
    "The International Space Station (ISS) is a habitable artificial satellite in low Earth orbit.",
    "SpaceX developed the Falcon 9 rocket and Dragon spacecraft for cargo and crew transport.",
    "The Hubble Space Telescope was launched in 1990 and has provided deep space images.",
    "Mars rovers like Curiosity and Perseverance explore the Martian surface.",
    "Astronauts must exercise in space to counteract muscle and bone loss.",
    "Black holes are regions of spacetime with gravitational forces so strong that nothing can escape.",
    "Satellites orbit Earth for communication, navigation, and weather monitoring.",
    "The Artemis program aims to return humans to the Moon by the mid-2020s.",
    "Space tourism is being developed by companies like Blue Origin and Virgin Galactic."
]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents)


dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

st.set_page_config(page_title="🚀 Space Help Bot", page_icon="🛰️", layout="centered")

st.markdown("""
    <style>
        .top-bar {
            background-color: #0B3D91;
            padding: 12px;
            text-align: center;
            color: white;
            font-size: 22px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
    </style>
    <div class="top-bar">🚀 Space Knowledge Bot</div>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = [("Bot", "Hello 👋! I am your Space Assistant. Ask me anything about space.")]

with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your space question:")
    submit = st.form_submit_button("Send")

if submit and user_input:
    st.session_state.history.append(("You", user_input))

    query_embedding = model.encode([user_input])
    distances, indices = index.search(np.array(query_embedding), k=1)

    best_answer = documents[indices[0][0]]

    st.session_state.history.append(("Bot", best_answer))

for speaker, message in st.session_state.history:
    if speaker == "You":
        st.markdown(f"""
        <div style="text-align:right; background-color:#DCF8C6; padding:12px; 
        border-radius:15px; margin:8px; max-width:75%; float:right; clear:both; box-shadow:0 2px 5px rgba(0,0,0,0.15);">
        🧑 <b>You:</b> {message}
        </div><br><br>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="text-align:left; background-color:#FFFFFF; padding:12px; 
        border-radius:15px; margin:8px; max-width:75%; float:left; clear:both; box-shadow:0 2px 5px rgba(0,0,0,0.15);">
        🤖 <b>Bot:</b> {message}
        </div><br><br>
        """, unsafe_allow_html=True)

