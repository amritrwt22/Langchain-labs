from langchain_huggingface import HuggingFaceEmbeddings
# no dotenv required, this script pulls the model from hugging face
# and runs it locally

embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

embedding = embedding_model.embed_documents(documents)
print(str(embedding))