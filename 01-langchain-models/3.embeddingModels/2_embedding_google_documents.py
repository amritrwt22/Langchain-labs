from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-embedding-001"
documents = [
    "Luffy is character from one piece"
    "Naruto lives in hidden leaf village"
    "kyokasuigetsu is zanpakuto of aizen sosuke"
]

embedding_model = GoogleGenerativeAIEmbeddings(model=MODEL)

embeddings = embedding_model.embed_documents(documents)

print(str(embeddings))