import os
import pandas as pd
import gradio as gr
from dotenv import load_dotenv
from transformers import pipeline
from langchain_community.document_loaders import DataFrameLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY")

# Hugging Face Models
zero_shot_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Load Dataset
df = pd.read_csv("data/books.csv")
df["combined_text"] = df.apply(
    lambda row: f"Title: {row['title']}, Author: {row['author']}, Genre: {row['genre']}, Description: {row['description']}", 
    axis=1
)

# Vector Store Setup
loader = DataFrameLoader(df, page_content_column="combined_text")
docs = loader.load()
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
vector_db = Chroma.from_documents(docs, embeddings, collection_name="book_collection")

def recommend_books(user_query, target_mood):
    candidate_genres = ["Sci-Fi", "Psychological Thriller", "Self-Help", "Fantasy"]
    zero_shot_res = zero_shot_classifier(user_query, candidate_labels=candidate_genres)
    top_predicted_genre = zero_shot_res["labels"][0]

    sentiment_res = sentiment_analyzer(user_query)[0]
    query_sentiment = sentiment_res["label"]

    retrieved_docs = vector_db.similarity_search(user_query, k=3)

    results = []
    for doc in retrieved_docs:
        meta = doc.metadata
        results.append({
            "Title": meta.get("title"),
            "Author": meta.get("author"),
            "Genre": meta.get("genre"),
            "Sentiment/Tone": meta.get("sentiment_tone"),
            "Description": meta.get("description")
        })

    recommendations_df = pd.DataFrame(results)
    summary_text = f"**Genre:** {top_predicted_genre} | **Sentiment:** {query_sentiment} | **Mood:** {target_mood}"
    return summary_text, recommendations_df

with gr.Blocks(theme=gr.themes.Soft(), title="LLM Book Recommender") as demo:
    gr.Markdown("# 📚 LLM-Based Semantic Book Recommender Engine")
    with gr.Row():
        with gr.Column():
            user_input = gr.Textbox(lines=3, label="Your Reading Preference")
            mood_dropdown = gr.Dropdown(choices=["Inspiring", "Dark & Suspenseful", "Thought-provoking"], value="Thought-provoking", label="Preferred Mood")
            submit_btn = gr.Button("Get Recommendations", variant="primary")
        with gr.Column():
            analysis_output = gr.Markdown(label="Query Analysis")
            recommendation_table = gr.Dataframe(label="Top Recommended Books")

    submit_btn.click(fn=recommend_books, inputs=[user_input, mood_dropdown], outputs=[analysis_output, recommendation_table])

if __name__ == "__main__":
    demo.launch()
