import streamlit as st
import json
import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ----------------------------------------------------
# 1. Page Configuration & Custom CSS (Rich Aesthetics)
# ----------------------------------------------------
st.set_page_config(
    page_title="EduAI Semantic Search",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stTextInput input {
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 1.05rem;
    }
    
    h1 {
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px !important;
    }
    
    .subtitle {
        color: #888888;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 2. Data Loading & Helper Functions
# ----------------------------------------------------
def load_and_parse_data(filepath):
    """Loads and standardizes records from the JSON dataset."""
    if not os.path.exists(filepath):
        return None, f"File '{filepath}' not found."
    
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        return None, "Error parsing JSON file. The file may be corrupt."
    except Exception as e:
        return None, f"An unexpected error occurred: {str(e)}"
    
    parsed_records = []
    errors = 0
    for idx, rec in enumerate(data):
        embedding = rec.get("embedding")
        if not embedding or not isinstance(embedding, list):
            errors += 1
            continue
            
        video_title = rec.get("video_title") or rec.get("title") or f"Microsoft AI Show Segment {idx+1}"
        summary = rec.get("summary") or rec.get("description") or "No summary transcript available for this segment."
        timestamp = rec.get("timestamp") or "00:00"
        video_url = rec.get("video_url") or rec.get("url") or "https://www.youtube.com"
        
        youtube_link = rec.get("youtube_link")
        if not youtube_link:
            seconds = 0
            try:
                parts = timestamp.split(":")
                if len(parts) == 2:
                    seconds = int(parts[0]) * 60 + int(parts[1])
                elif len(parts) == 3:
                    seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
            except Exception:
                pass
            
            if seconds > 0:
                sep = "&" if "?" in video_url else "?"
                youtube_link = f"{video_url}{sep}t={seconds}s"
            else:
                youtube_link = video_url
                
        parsed_records.append({
            "video_title": video_title,
            "summary": summary,
            "timestamp": timestamp,
            "youtube_link": youtube_link,
            "embedding": embedding
        })
        
    return parsed_records, f"Loaded {len(parsed_records)} segments successfully (Skipped {errors} records with missing/invalid embeddings)."

def get_query_embedding_openai(query, api_key):
    """Generates query embedding vector using OpenAI or OpenRouter API."""
    try:
        # Detect if it's an OpenRouter API key
        if api_key.startswith("sk-or-"):
            client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1"
            )
            model_name = "openai/text-embedding-ada-002"
        else:
            client = OpenAI(api_key=api_key)
            model_name = "text-embedding-ada-002"

        response = client.embeddings.create(
            input=[query],
            model=model_name
        )
        return response.data[0].embedding
    except Exception as e:
        raise RuntimeError(f"API Error: {str(e)}")

def get_demo_query_embedding(query):
    """Simulates realistic embeddings for demo purposes based on query keywords."""
    query_lower = query.lower()
    
    # Map keywords to mock vector indexes matching sample data generators
    if "jupyter" in query_lower or "notebook" in query_lower:
        topic_idx = 0
    elif "rstudio" in query_lower or "r" in query_lower:
        topic_idx = 1
    elif "compute" in query_lower or "target" in query_lower or "cluster" in query_lower:
        topic_idx = 2
    elif "prompt" in query_lower or "engineering" in query_lower or "llm" in query_lower:
        topic_idx = 3
    elif "deploy" in query_lower or "production" in query_lower or "endpoint" in query_lower:
        topic_idx = 4
    else:
        vec = np.random.normal(0, 1, 1536)
        return (vec / np.linalg.norm(vec)).tolist()
        
    vec = np.array([1.0 if i % 10 == topic_idx else 0.0 for i in range(1536)])
    vec = vec / np.linalg.norm(vec)
    noise = np.random.normal(0, 0.05, 1536)
    vec = vec + noise
    vec = vec / np.linalg.norm(vec)
    return vec.tolist()

def calculate_cosine_similarity(vec_a, vec_b):
    """Computes cosine similarity between two vectors using numpy."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))

# ----------------------------------------------------
# 3. Sidebar UI Elements
# ----------------------------------------------------
st.sidebar.markdown("### ⚙️ Settings & Configuration")
dataset_file = st.sidebar.text_input("Dataset JSON File", value="embedding_index_3m.json")

demo_mode = st.sidebar.checkbox(
    "Enable Demo/Mock Mode", 
    value=False, 
    help="Enable this to run search queries using mock similarity without an OpenAI API Key."
)

default_key = os.getenv("OPENAI_API_KEY", "")
openai_api_key = ""
if not demo_mode:
    openai_api_key = st.sidebar.text_input(
        "OpenAI API Key", 
        type="password", 
        value=default_key,
        placeholder="sk-...", 
        help="Required to embed queries using OpenAI's text-embedding-ada-002 model."
    )
    if not openai_api_key:
        st.sidebar.warning("⚠️ Please provide your OpenAI API Key to perform live queries, or switch to Demo Mode.")
else:
    st.sidebar.info("💡 Running in **Demo Mode**.")

# ----------------------------------------------------
# 4. Main Page App Logic
# ----------------------------------------------------
st.markdown("<h1>🎥 EduAI YouTube Video Segment Finder</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Semantic search engine for the Microsoft AI Show series transcripts</p>", unsafe_allow_html=True)

# Load data
records, message = load_and_parse_data(dataset_file)

if records is None:
    st.error(f"❌ Error loading dataset: {message}")
else:
    st.sidebar.success(f"✓ {message}")
    
    # Query Search Input
    query = st.text_input("What topic or question are you looking for?", placeholder="e.g., What are Jupyter Notebooks?")
    
    if st.button("Search segments", type="primary"):
        if not query.strip():
            st.warning("Please enter a query to search.")
        elif not demo_mode and not openai_api_key:
            st.error("Please provide an OpenAI API Key in the sidebar or check 'Enable Demo/Mock Mode' to test without a key.")
        else:
            with st.spinner("Generating query embedding & matching segments..."):
                try:
                    # 1. Embed user query
                    if demo_mode:
                        query_vector = get_demo_query_embedding(query)
                    else:
                        query_vector = get_query_embedding_openai(query, openai_api_key)
                    
                    # 2. Calculate similarity for all items
                    scored_results = []
                    for rec in records:
                        sim_score = calculate_cosine_similarity(query_vector, rec["embedding"])
                        scored_results.append((sim_score, rec))
                    
                    # 3. Sort results by score (descending)
                    scored_results.sort(key=lambda x: x[0], reverse=True)
                    
                    # 4. Retrieve Top-5
                    top_results = scored_results[:5]
                    
                    # 5. Display Output
                    st.markdown(f"### 🎯 Top 5 Semantic Matches for: *\"{query}\"*")
                    
                    for idx, (score, rec) in enumerate(top_results):
                        # Extract video ID and start time from youtube_link for embed URL
                        yt_link = rec['youtube_link']
                        vid_id = ""
                        start_sec = 0
                        try:
                            # Parse video ID from ?v= or youtu.be/
                            if "v=" in yt_link:
                                vid_id = yt_link.split("v=")[1].split("&")[0]
                            elif "youtu.be/" in yt_link:
                                vid_id = yt_link.split("youtu.be/")[1].split("?")[0]
                            # Parse start time
                            if "t=" in yt_link:
                                t_str = yt_link.split("t=")[1].split("s")[0]
                                start_sec = int(t_str)
                        except Exception:
                            pass

                        embed_url = f"https://www.youtube.com/embed/{vid_id}?start={start_sec}&autoplay=0" if vid_id else ""

                        # Construct a premium HTML card structure for the result
                        st.markdown(
                            f"""
                            <div style="
                                background-color: var(--background-secondary-color, rgba(128, 128, 128, 0.05));
                                border: 1px solid rgba(128, 128, 128, 0.2);
                                border-radius: 12px;
                                padding: 20px;
                                margin-bottom: 6px;
                                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
                            ">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 10px;">
                                    <h4 style="margin: 0; font-size: 1.2rem; font-weight: 600; color: inherit;">{rec['video_title']}</h4>
                                    <div style="display: flex; gap: 8px;">
                                        <span style="background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%); color: white; padding: 4px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;">
                                            Match Score: {score:.3f}
                                        </span>
                                        <span style="background-color: rgba(128, 128, 128, 0.2); padding: 4px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 500; color: inherit;">
                                            ⏱️ {rec['timestamp']}
                                        </span>
                                    </div>
                                </div>
                                <p style="margin: 0 0 16px 0; font-size: 0.98rem; line-height: 1.5; color: inherit; opacity: 0.85;">
                                    {rec['summary']}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # Inline iframe embed — bypasses regional restrictions on /watch?v= pages
                        if embed_url:
                            with st.expander("▶️ Play Segment Inline 🎥"):
                                st.components.v1.iframe(embed_url, height=360)
                        else:
                            st.markdown(f"[▶️ Open on YouTube]({yt_link})")
                except Exception as e:
                    st.error(f"Error during search: {str(e)}")
