from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from pathlib import Path
import re
from langchain_huggingface import HuggingFaceEmbeddings  

# ----------Loading PDF----------

pdfpath=Path(__file__).parent/"Law.pdf"
loader=PyPDFLoader(file_path=pdfpath)
docs=loader.load()
for doc in docs:
    doc.page_content = re.sub(r'\s+', ' ', doc.page_content)
# ----------Chunking----------

splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=300
)

Chunk=splitter.split_documents(documents=docs)

# ----------Vector Embedding----------

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
client = QdrantClient(url="http://localhost:6333")

#----------Vector Database----------

vector_store=QdrantVectorStore.from_documents(
    documents=Chunk,
    embedding=embedding_model,
    collection_name="Lawbook_vectors",
    distance="Cosine"
)
print("Embedding done")



