from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant"
)

# Load data manually
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

docs = [Document(page_content=text)]

# Split
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

# Vector DB
db = FAISS.from_documents(chunks, embeddings)
retriever = db.as_retriever()

messages = []

print("🤖 Chatbot started (type 0 to exit)")

while True:
    user_input = input("You: ")

    if user_input == "0":
        break

    retrieved_docs = retriever.get_relevant_documents(user_input)
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
Answer based on the context:

{context}

Question: {user_input}
"""

    messages.append(HumanMessage(content=prompt))

    response = llm.invoke(messages)
    reply = response.content

    print("Bot:", reply)

    messages.append(AIMessage(content=reply))