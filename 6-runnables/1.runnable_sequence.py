# --- Prompts / Instructions for This File ---
# File purpose: Build a two-stage LangChain RunnableSequence using Google Gemini.
# Stage 1 (prompt1 -> model -> parser): Generate a quote attributed to a named anime character.
# Stage 2 (prompt2 -> model -> parser): Explain the meaning of the generated quote.
# Execution: Invoke `chain.invoke({"name": "<character_name>"})` to run both stages end-to-end.
# ------------------------------------------

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()

# prompttemplate object - runnable
prompt1 = PromptTemplate(
    template='write a anime quote from famous anime characters named {name}',
    input_variables=['name']
)

# model object - runnable
MODEL = "gemini-3.1-flash-lite"
model = ChatGoogleGenerativeAI(model=MODEL)

# parser object - runnable
parser = StrOutputParser()

# prompttemplate object - runnable
prompt2 = PromptTemplate(
    template='explain the following quote meaning - {quote}',
    input_variables=['quote']
)

# now lets build a chain using all therse runnable objects (componenets)
# this chain itself is a runnable
#chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

# invoke chain with the arguments as input of first component of the chain, rest components
# input is the output of the previous component
#print(chain.invoke({'name':'Luffy'}))



# or we can split the chain into two parts and run them one by one if we want to see
# output of both the chains
# later if we want we can combine these two chains aswell as they are runnables as well.
chain1 = RunnableSequence(prompt1, model, parser)
chain2 = RunnableSequence(prompt2, model, parser)

quote = chain1.invoke({'name':'luffy'})
meaning = chain2.invoke({'quote':quote})

# print("#####################This is the quote################: /n", quote)
# print("#####################Meaning of quote#################: /n", meaning)




# combining two chains into a single chain.
singlechain = RunnableSequence(chain1, chain2)
meaning = singlechain.invoke({'name':'luffy'})
print(meaning)








