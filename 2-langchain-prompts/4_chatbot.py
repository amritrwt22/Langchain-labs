from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# creating the model object
MODEL = "gemini-3.1-flash-lite"
model = ChatGoogleGenerativeAI(model=MODEL)

chat_history = [
    SystemMessage(content='You are a helpful AI assistant')
]

while True:
    # take the user input and add to history 
    user_input = input('You: ')
    chat_history.append(HumanMessage(content=user_input))
    
    # stop the loop on exit
    if user_input == 'exit':
        break
    
    # the complete chat_history becomes the prompt to model
    response = model.invoke(chat_history)
    print(type(response))
    
    # the response of a chat model is AIMessage already so we dont need AIMessage class to wrap the response content again
    # also this will lose other metadata associated with original response
    #chat_history.append(AIMessage(content=response.content))
    chat_history.append(response) # this is good, response is already an AIMessage and all metadata preserved
    print("AI: ",response.content)
    