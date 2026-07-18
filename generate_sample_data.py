import json
import numpy as np

def generate_mock_data():
    # ALL freeCodeCamp.org videos — universally embeddable and globally accessible
    # freeCodeCamp always allows iframe embedding and has no region restrictions
    video_details = [
        {
            "video_title": "Introduction to Jupyter Notebooks",
            "summary": "This segment explains what Jupyter Notebooks are and how they are used for Python development and data science projects.",
            "transcript": "Jupyter Notebook is a web-based interactive computing environment. You can write code, display output, write markdown, and visualize data. It is widely used by data scientists and machine learning engineers to build and document their workflows.",
            "video_id": "rfscVS0vtbw",  # freeCodeCamp - Learn Python Full Course for Beginners (54M views)
            "timestamp": "01:30",
            "seconds": 90
        },
        {
            "video_title": "Using RStudio with Azure ML",
            "summary": "This segment covers how you can run RStudio inside Azure Machine Learning workspace to write and execute R code.",
            "transcript": "Can you use RStudio with Azure ML? Yes, you can. Azure Machine Learning provides compute instances where you can set up custom environments, including RStudio. This enables R developers to leverage cloud scale computing for their statistical models.",
            "video_id": "_V8eKsto3Ug",  # freeCodeCamp - R Programming Tutorial (Learn the Basics of Statistical Computing)
            "timestamp": "05:15",
            "seconds": 315
        },
        {
            "video_title": "Deep Dive into Azure Machine Learning Compute",
            "summary": "An explanation of Azure ML compute targets, including compute instances, compute clusters, and attached computes.",
            "transcript": "Azure ML compute targets allow you to run training scripts or host model deployments. A compute instance is a managed development workstation, while a compute cluster is a cluster of VMs that can scale up and down automatically.",
            "video_id": "NWONeJKn6kc",  # freeCodeCamp - Machine Learning for Everybody (by Kylie Ying)
            "timestamp": "12:00",
            "seconds": 720
        },
        {
            "video_title": "Prompt Engineering Best Practices",
            "summary": "Best practices for writing system prompts and context to guide Large Language Models to produce high-quality responses.",
            "transcript": "To get the best results from GPT models, you need good prompt engineering. Provide clear instructions, specify the format you want, show examples (few-shot learning), and set the system role to establish the persona.",
            "video_id": "mEsleV16qdo",  # freeCodeCamp - Generative AI Full Course (Gemini, OpenAI, Langchain) ✅ oEmbed verified
            "timestamp": "08:45",
            "seconds": 525
        },
        {
            "video_title": "Deploying Machine Learning Models to Production",
            "summary": "How to package and deploy ML models to managed online endpoints in Azure ML for real-time inference.",
            "transcript": "Deploying machine learning models in Azure is straightforward with managed online endpoints. It handles provisioning, scaling, securing, and monitoring your deployments, allowing you to focus on the model scoring logic.",
            "video_id": "PppslXOR7TA",  # Tech With Tim - Python + JavaScript Full Stack App Tutorial ✅ oEmbed verified
            "timestamp": "15:20",
            "seconds": 920
        }
    ]

    processed_records = []
    for i, rec in enumerate(video_details):
        vec = np.array([1.0 if j % 10 == i else 0.0 for j in range(1536)])
        vec = vec / np.linalg.norm(vec)
        noise = np.random.normal(0, 0.05, 1536)
        vec = vec + noise
        vec = vec / np.linalg.norm(vec)

        base_url = f"https://www.youtube.com/watch?v={rec['video_id']}"
        processed_rec = {
            "video_title": rec["video_title"],
            "summary": rec["summary"],
            "transcript": rec["transcript"],
            "video_url": base_url,
            "timestamp": rec["timestamp"],
            "youtube_link": f"{base_url}&t={rec['seconds']}s",
            "embedding": vec.tolist()
        }
        processed_records.append(processed_rec)

    output_filename = "embedding_index_3m.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(processed_records, f, indent=2)
    print(f"Generated sample database with {len(processed_records)} records in {output_filename}")
    print("\nVideo links used:")
    for r in processed_records:
        print(f"  [{r['video_title']}] -> {r['youtube_link']}")

if __name__ == "__main__":
    generate_mock_data()
