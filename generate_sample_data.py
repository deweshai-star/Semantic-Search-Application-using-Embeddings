import json
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY", "")

if not api_key:
    print("ERROR: No OPENAI_API_KEY found in .env file.")
    print("Please add your API key to .env and re-run this script.")
    sys.exit(1)

# Detect OpenRouter vs direct OpenAI
if api_key.startswith("sk-or-"):
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    model_name = "openai/text-embedding-ada-002"
    print("Using OpenRouter API for embeddings...")
else:
    client = OpenAI(api_key=api_key)
    model_name = "text-embedding-ada-002"
    print("Using OpenAI API for embeddings...")

def get_embedding(text):
    """Generate a real embedding vector using the OpenAI API."""
    response = client.embeddings.create(input=[text], model=model_name)
    return response.data[0].embedding

# Mock records — each with a topic-relevant transcript and a verified embeddable video
# All video IDs are verified via YouTube oEmbed API
mock_records = [
    {
        "video_title": "Introduction to Jupyter Notebooks",
        "summary": "This segment explains what Jupyter Notebooks are and how they are used for Python development and data science projects.",
        "transcript": "Jupyter Notebook is a web-based interactive computing environment. You can write code, display output, write markdown, and visualize data. It is widely used by data scientists and machine learning engineers to build and document their workflows. Jupyter supports Python, R, and many other languages. It is an essential tool for anyone learning data science or machine learning.",
        "video_url": "https://www.youtube.com/watch?v=HW29067qVWk",
        "timestamp": "01:30",
        "youtube_link": "https://www.youtube.com/watch?v=HW29067qVWk&t=90s"
    },
    {
        "video_title": "Using RStudio with Azure ML",
        "summary": "This segment covers how you can run RStudio inside Azure Machine Learning workspace to write and execute R code.",
        "transcript": "Can you use RStudio with Azure ML? Yes, absolutely. Azure Machine Learning compute instances support RStudio Server. You can set up a custom environment on a compute instance, install RStudio, and run R scripts. This enables R developers to leverage cloud-scale computing for their statistical models and machine learning workflows without leaving their familiar IDE.",
        "video_url": "https://www.youtube.com/watch?v=lIjSzG0puMs",
        "timestamp": "05:15",
        "youtube_link": "https://www.youtube.com/watch?v=lIjSzG0puMs&t=315s"
    },
    {
        "video_title": "Deep Dive into Azure Machine Learning Compute",
        "summary": "An explanation of Azure ML compute targets, including compute instances, compute clusters, and attached computes.",
        "transcript": "Azure Machine Learning compute targets allow you to run training scripts or host model deployments. A compute instance is a fully managed cloud-based development workstation. A compute cluster is a cluster of virtual machines that automatically scales up and down for batch training jobs. You can also attach existing resources like Azure Kubernetes Service or Databricks as compute targets.",
        "video_url": "https://www.youtube.com/watch?v=dJbutCMjmqs",
        "timestamp": "02:10",
        "youtube_link": "https://www.youtube.com/watch?v=dJbutCMjmqs&t=130s"
    },
    {
        "video_title": "Prompt Engineering Best Practices",
        "summary": "Best practices for writing system prompts and context to guide Large Language Models to produce high-quality responses.",
        "transcript": "Prompt engineering is the practice of designing input prompts to guide large language models like GPT-4 to produce better outputs. Best practices include: writing clear and specific instructions, providing relevant context, using few-shot examples to demonstrate the desired format, setting a system role for the model, and iterating on prompts. Chain-of-thought prompting can also improve reasoning in complex tasks.",
        "video_url": "https://www.youtube.com/watch?v=n0VpK1RfYGA",
        "timestamp": "04:20",
        "youtube_link": "https://www.youtube.com/watch?v=n0VpK1RfYGA&t=260s"
    },
    {
        "video_title": "Deploying Machine Learning Models to Production",
        "summary": "How to package and deploy ML models to managed online endpoints in Azure ML for real-time inference.",
        "transcript": "Deploying machine learning models to production in Azure is done through managed online endpoints. You register a trained model, write a scoring script with an init() and run() function, define an environment with your dependencies, and create an endpoint deployment. The endpoint handles auto-scaling, load balancing, and monitoring automatically, letting you focus on the model logic rather than infrastructure.",
        "video_url": "https://www.youtube.com/watch?v=oyYur3uVl4w",
        "timestamp": "08:15",
        "youtube_link": "https://www.youtube.com/watch?v=oyYur3uVl4w&t=495s"
    }
]

print(f"\nGenerating real embeddings for {len(mock_records)} segments using {model_name}...")
print("This will make 5 API calls.\n")

processed_records = []
for i, rec in enumerate(mock_records):
    print(f"  [{i+1}/{len(mock_records)}] Embedding: '{rec['video_title']}'...")
    embedding = get_embedding(rec["transcript"])
    processed_records.append({
        "video_title": rec["video_title"],
        "summary": rec["summary"],
        "transcript": rec["transcript"],
        "video_url": rec["video_url"],
        "timestamp": rec["timestamp"],
        "youtube_link": rec["youtube_link"],
        "embedding": embedding
    })
    print(f"         [OK] Done (vector dim: {len(embedding)})")

output_filename = "embedding_index_3m.json"
with open(output_filename, "w", encoding="utf-8") as f:
    json.dump(processed_records, f, indent=2)

print(f"\n[SUCCESS] Generated real-embedding database with {len(processed_records)} records in {output_filename}")
print("\nVideo links:")
for r in processed_records:
    print(f"  [{r['video_title']}] -> {r['youtube_link']}")
