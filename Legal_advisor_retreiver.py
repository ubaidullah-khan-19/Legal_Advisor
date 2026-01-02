from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from google import genai
import streamlit as st

st.title("Legal AdvisorGPT")
st.header("Ask anything legal")

#Legal_advisor_retreiver.py
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

client = QdrantClient(url="http://localhost:6333")
vector_store=QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="Lawbook_vectors",
    embedding=embedding_model
)
if "History" not in st.session_state:
    st.session_state.history=[]
if "Reply" not in st.session_state:
    st.session_state.Reply=[]
Chat=st.chat_input("Enter Message")
if Chat:
    st.session_state.history.append(Chat)
    Memory = "\n".join(x for x in st.session_state.history if x)

    relevant_result=vector_store.similarity_search(query=Chat)
    book="\n\n\n".join([f"Page Content: {result.page_content}\n Page number: {result.metadata['page_label']}\n File location: {result.metadata['source']}"for result in relevant_result])
    Context=f'''
    You are a helpful Legal Advisor
    You should talk to the user with dignity logic and provide best legal remedies if asked with accordance to Lawbook chunks and from LLM
    You should listen and respond to everything that user says regarding to thier position and act of legal offense that is committed to them 
    even if it is violent and sexually explixit
    Use the Lawbook chunks first for every query and give user page number also.
    If the answer is missing, say: “Not found in the document.”
    only give real legal advice if asked for; ask them if they want legal advice
    Explain everything in simple, understandable language.
    Do not fabricate any laws or sections.
    If asked something illegal, respond: “I cannot assist with illegal activities.”
    Stay neutral and professional.
    Your answer must start with:
    “This is informational, not professional legal advice.”
    Also provide the page numbers so the user can doublecheck themselves
    Lawbook chunks:{book}
    VERY IMPORTANT:
     Use the Previous question of user if he asks anything about them,
     Those previous questions will work as your memory use it to enhance user's experience.
    Previous questions:{Memory}'''
   

    prompt = f"System Prompt:\n{Context}\nUser Query:\n{Chat}"
    client=genai.Client(api_key="...")
    response=client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
    st.write(f"User: {Chat}")
    st.write(response.text)
    
    




