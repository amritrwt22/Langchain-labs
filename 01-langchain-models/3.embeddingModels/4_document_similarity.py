from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity 
# cosine similarity = cos(Theta), as Theta increases, similarity b/w vectors decreases 
# and cos(Theta) decreases. 
# cosine_distance = 1 - cosine_similarity.
import numpy as np

load_dotenv()

MODEL = "gemini-embedding-001"
embedding_model = GoogleGenerativeAIEmbeddings(model=MODEL)

documents = [
    "Monkey D. Luffy is the rubber-bodied captain of the Straw Hat Pirates, driven by his dream to find the One Piece and become King of the Pirates.",
    "Roronoa Zoro is a master swordsman who wields three blades at once and strives to become the world's greatest swordsman.",
    "Naruto Uzumaki is an energetic ninja from the Hidden Leaf Village who houses the Nine-Tails fox spirit and aims to become Hokage.",
    "Itachi Uchiha is a prodigy ninja who slaughtered his own clan to prevent a civil war, secretly protecting his younger brother Sasuke from the shadows.",
    "Ichigo Kurosaki is a high school student who gains the powers of a Soul Reaper to protect his loved ones from evil spirits called Hollows.",
    "Sosuke Aizen is a former Soul Reaper captain who orchestrated a massive betrayal using his sword's power of complete hypnosis."
]

query = "who uses complete hypnosis to betray the soul reapers?"

doc_embedding = embedding_model.embed_query(query)
query_embedding = embedding_model.embed_documents(documents)


similarity_scores = cosine_similarity([doc_embedding], query_embedding)[0] # embeddings come in list of list, [0] makes [[]] to []
print(similarity_scores)


index, score = sorted(list(enumerate(similarity_scores)),key=lambda x:x[1])[-1]
print(query)
print(documents[index])
print("similarity score is:", score)

 