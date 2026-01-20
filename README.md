# assignment-3
Ai Advanced Course Warda Adan
# Question 1: Context Window in Language Models
# Define the context window
The context window is the maximum number of tokens (words, punctuation, and symbols) that a language model can read and remember at one time when generating a response. It includes both user input and previous conversation history.
# Why is the context window typically kept small?
Context windows are kept limited because:
1.Memory constraints: Larger windows require more RAM and processing power.
2.Cost efficiency: Processing more tokens increases API costs.
3.Speed: Smaller windows allow faster responses.
4.Relevance: Older context may become less useful over time.
#  Which OpenAI model has the largest context window?
As of recent updates, GPT-4.1 and GPT-4o models support very large context windows (up to 128k tokens), making them suitable for analyzing long documents and large conversations.
# Question 2: Challenges, Embeddings, and Fine-Tuning
# Main challenges in training and deploying models
1.Data Bias: Models learn biases from data → mitigated using diverse datasets.
2.Overfitting: Model memorizes data → addressed using regularization & validation.
3.High Computational Cost: Training large models requires GPUs → optimized with cloud infrastructure.
4.Hallucinations: Models may generate incorrect info → reduced via prompt engineering and fine-tuning.
5.Security & Privacy: Sensitive data risks → mitigated using filters and access control.
#  Embeddings
Embeddings convert text into numerical vectors that represent semantic meaning. They are used for:
Search engines
Chatbots
Recommendation systems
Clustering and similarity detection
# Model Fine-Tuning
Fine-tuning means retraining a model on a custom dataset to specialize it for a specific task (e.g., medical chatbot, customer support bot).
#  Question 3: Sentiment Analysis App (OpenAI)
1. Concept:
User enters text → Model classifies it as Positive, Negative, or Neutral.
# Python Code:

import openai

openai.api_key = "YOUR_API_KEY"

def analyze_sentiment(text):
    prompt = f"Classify the sentiment of the following text as Positive, Negative, or Neutral:\n{text}"

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message["content"]

text = input("Enter text for sentiment analysis: ")
result = analyze_sentiment(text)
print("Sentiment:", result)
#  Question 4: Text Similarity using OpenAI API
# Python Program:
import openai

openai.api_key = "YOUR_API_KEY"

def compare_texts(text1, text2):
    if not text1 or not text2:
        return "Error: One or both inputs are empty."

    prompt = f"Compare the similarity between the following two texts and give a similarity score (0-100):\nText 1: {text1}\nText 2: {text2}"

    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message["content"]
    except Exception as e:
        return f"API Error: {e}"

text1 = input("Enter first text: ")
text2 = input("Enter second text: ")
result = compare_texts(text1, text2)
print("Similarity Result:", result)
# Question 5: Blog Generator using OpenAI API
# Python Program
import openai

openai.api_key = "YOUR_API_KEY"

topic = input("Enter blog topic: ")

try:
    prompt = f"""
    Generate a blog post on the topic: {topic}.
    Include:
    - Title
    - Description (300 words)
    - Keywords
    - SEO Meta Title
    - SEO Meta Description
    - Image description
    """

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nGenerated Blog Content:\n")
    print(response.choices[0].message["content"])

except Exception as e:
    print("Error:", e)
   # Question 6: Hugging Face Overview
# What is Hugging Face?
Hugging Face is an AI platform providing thousands of pre-trained models for NLP, computer vision, and more.
1. Transformers
A library by Hugging Face that provides easy access to state-of-the-art models like BERT, GPT, RoBERTa.
2. Pipeline
A pipeline simplifies tasks like sentiment analysis, translation, or summarization with just one line of code.
3. Hugging Face API
Allows developers to run models via cloud APIs without installing anything locally.
   # Question 7: Sentiment Analyzer using Hugging Face
# Python Code:
from transformers import pipeline

sentiment_analyzer = pipeline("sentiment-analysis")

text = input("Enter a sentence: ")
result = sentiment_analyzer(text)

print("Sentiment:", result[0]['label'])
print("Confidence:", result[0]['score'])
# Question 8: Company & Location Extraction (NER)
#  Python Code:
from transformers import pipeline

ner = pipeline("ner", grouped_entities=True)

text = input("Enter news article text: ")
entities = ner(text)

for entity in entities:
    if entity['entity_group'] in ["ORG", "LOC"]:
        print(f"{entity['entity_group']}: {entity['word']}")
# Question 9: Text Generator using Hugging Face
# Python Code:
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

prompt = input("Enter a prompt: ")
result = generator(prompt, max_length=100, num_return_sequences=1)

print("Generated Text:\n", result[0]['generated_text'])
# Question 10: Tokenization using BERT Tokenizer
# Python Code:
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

sentence = input("Enter a sentence to tokenize: ")
tokens = tokenizer.tokenize(sentence)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("Tokens:", tokens)
print("Token IDs:", token_ids)
