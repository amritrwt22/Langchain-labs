from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-3.1-flash-lite"
model = ChatGoogleGenerativeAI(model=MODEL)

response = model.invoke("write poem on sosuke aizen")
print(response.content)