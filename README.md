# 🎥 Semantic Search Application using Embeddings

> A semantic search engine for the **Microsoft AI Show** YouTube series, built with Python, OpenAI Embeddings, and Streamlit.

Students can enter a natural language query (e.g., *"What are Jupyter Notebooks?"* or *"How do I deploy ML models?"*) and instantly retrieve the most relevant video segments from the Microsoft AI Show series — ranked by semantic similarity.

---

## 🚀 Live Demo

![App Screenshot](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit)

Search for any AI/ML topic → get ranked video segments with inline YouTube player.

---

## ✨ Features

- **Semantic Search** — Uses OpenAI `text-embedding-ada-002` to understand query intent, not just keywords
- **Cosine Similarity Ranking** — Fast local vector math (numpy) ranks all segments by relevance
- **Inline Video Player** — Expands a YouTube iframe directly in the app, seeking to the exact segment timestamp
- **Demo/Mock Mode** — Works fully offline without an API key using keyword-based mock embeddings
- **OpenRouter Support** — Accepts both OpenAI keys (`sk-...`) and OpenRouter keys (`sk-or-v1-...`)
- **Premium UI** — Dark-mode friendly, gradient headers, card layouts, Google Fonts

---

## 🏗️ Architecture

```
User Query
    │
    ▼
OpenAI Embedding API (text-embedding-ada-002)
    │
    ▼
Cosine Similarity ←── Pre-computed Embeddings (embedding_index_3m.json)
    │
    ▼
Top-5 Ranked Video Segments
    │
    ▼
Streamlit UI with Inline YouTube Player
```

---

## 📦 Setup & Installation

### Prerequisites
- Python 3.8+
- An OpenAI API key **or** an [OpenRouter](https://openrouter.ai/) API key

### 1. Clone the repository
```bash
git clone https://github.com/deweshai-star/Semantic-Search-Application-using-Embeddings.git
cd "Semantic Search Application using Embeddings"
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your API key
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_api_key_here
```
> Supports both OpenAI keys (`sk-...`) and OpenRouter keys (`sk-or-v1-...`)

### 5. Set up the dataset
The app uses `embedding_index_3m.json` — a JSON array of video segment records.

**For demo/testing**, generate a mock dataset:
```bash
python generate_sample_data.py
```

**For production**, use the real Microsoft AI Show dataset (pre-computed embeddings for 3-minute segments).

### 6. Run the app
```bash
streamlit run app.py
```

Navigate to **http://localhost:8501**

---

## 📊 Dataset Format

Each record in `embedding_index_3m.json` must follow this schema:

```json
{
  "video_title": "Introduction to Azure Machine Learning",
  "summary": "A brief description of this video segment.",
  "transcript": "The raw transcript text for this 3-minute chunk.",
  "video_url": "https://www.youtube.com/watch?v=VIDEO_ID",
  "timestamp": "12:30",
  "youtube_link": "https://www.youtube.com/watch?v=VIDEO_ID&t=750s",
  "embedding": [0.021, -0.003, ...]
}
```

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **Embeddings** | OpenAI `text-embedding-ada-002` via OpenAI / OpenRouter API |
| **Similarity** | NumPy (cosine similarity) |
| **Video Playback** | YouTube iframe embed (`/embed/` URL) |
| **Config** | python-dotenv |

---

## 📁 Project Structure

```
├── app.py                    # Main Streamlit application
├── generate_sample_data.py   # Mock dataset generator (for testing)
├── embedding_index_3m.json   # Dataset (pre-computed embeddings)
├── requirements.txt          # Python dependencies
├── .env                      # API key (NOT committed — add your own)
└── README.md
```

---

## 🔐 Security

- The `.env` file is excluded from version control via `.gitignore`
- **Never commit your API key** to a public repository

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙌 Acknowledgements

- [Microsoft AI Show](https://learn.microsoft.com/en-us/shows/ai-show/) — for the original video content
- [OpenAI](https://openai.com/) — for text embedding models
- [Streamlit](https://streamlit.io/) — for the rapid UI framework
- [IITM BS Degree Programme](https://study.iitm.ac.in/) — Prompt Engineering course project
