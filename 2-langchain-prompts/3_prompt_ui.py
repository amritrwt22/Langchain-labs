from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import PromptTemplate, load_prompt

load_dotenv()

# creating the model object
MODEL = "gemini-3.1-flash-lite"
model = ChatGoogleGenerativeAI(model=MODEL)

# UI using streamlit for providing the dropdowns to user for selecting the variables of prompt
st.header('Research Tool')
paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)
style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)
length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
)
# now load the prompt template
template = load_prompt('2-langchain-prompts/template.json')

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content)

# this runs when the summarize button is clicked
if st.button('Summarize'):
    chain = template | model
    with st.spinner("Generating summary..."):
        response = chain.invoke(
            {
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            }
        )
    clean_text = extract_text(response.content)
    st.markdown(clean_text)
    
