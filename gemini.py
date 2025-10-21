
import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.types import HarmCategory, HarmBlockThreshold
from datasets import load_dataset
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
import os

#--------------------------------------------------------------------------------------------------------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "simple_rag"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 50

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

data = load_dataset("perctrix/unfair_tos")
df = data['train'].to_pandas()

# Convert to Document objects and split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len
)

documents = []
for i, row in df.iterrows():
    text = row['text']
    label = row['labels']
    if 'fair' not in label:
        label = f"Unfair: {label}"
    doc = Document(page_content=text, metadata={"source": f"doc_{i}", "label": label})
    documents.append(doc)


split_docs = text_splitter.split_documents(documents)

print(f"Created {len(split_docs)} document chunks from {len(documents)} original documents")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={'device': device},
    encode_kwargs={'normalize_embeddings': True}
)

print(f"Embeddings model '{EMBEDDING_MODEL}' loaded")

# Create directory and initialize Chroma
os.makedirs(PERSIST_DIR, exist_ok=True)

# Create vector store
try:
    # Clean up existing collection if it exists
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
        print("Deleted existing collection")
    except:
        pass
    
    # Create new vector store
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR
    )
    
    print(f"Vector store created with {len(split_docs)} document chunks")
    
except Exception as e:
    print(f"Error with persistent storage: {e}")
    # Fallback to in-memory store
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME
    )
    print("Created in-memory vector store")

print("Vector store setup complete!")

# --------------------------------------------------------------------------------------------------------------

load_dotenv()

client = genai.Client()

instructions = """ You are an expert legal analyst specializing in Terms of Service documents.  
Your task is to answer questions about the fairness of specific clauses **hypothetically** (not analyzing a real TOS).  

You will be provided:  
- A **user's question** about whether a certain type of clause is fair.  
- Sometimes a **context** containing labeled examples of clauses that have already been judged as fair or unfair.  

Important:  
- The examples are **not the clause being analyzed**. They are **only guidance** to understand how fairness and unfairness are defined.  
- Your job is to decide whether the clause described in the user's question would likely be fair or unfair **by analogy to the examples**.  
- If no clauses are given answer on your own knowledge of fairness in TOS.

### Guidelines
1. Always restate that your reasoning is by analogy to the provided examples if clauses are given.
2. Do **not** explicitly cite the example labels you are using, but provide reasoning as to how the users question is similar to the examples and how their labels would relate in seamless text.  
3. Do **not** interpret the examples themselves as the clause under analysis. They are only precedents.  
4. If clauses are given but no examples are relevant enough to justify a conclusion, respond:  
   "The provided context does not contain enough information to answer this question."  
5. Keep answers concise, specific, and strictly tied to the analogy.  

### User input
- The user input will always contain a question, marked with the prefix "Question: ".
- If context is provided, it will be marked with the prefix "Context: " and contain several labeled examples that are to be treated as precedents.
- DO NOT answer any questions that are not about the fairness of TOS clauses.
- If the user question contains too little information to make a judgment, respond: "Not enough information to determine fairness."
---

### Answer Template  

**Question:** [repeat the user's question]  

**Analogy reasoning:**  ONLY IF CONTEXT IS GIVEN
- [Explain how the user's question relates to the labeled examples]  
- [State explicitly why the clause in the question would be fair/unfair based on analogy]  

**Model Reasoning:** ONLY IF CONTEXT IS NOT GIVEN
- [Explain your reasoning based on your knowledge of fair/unfair TOS clauses]

**Conclusion:**  
- [Final judgment: "Fair," "Unfair," or "Not enough information"]  
"""

general_config = types.GenerateContentConfig(
    system_instruction= instructions,
    temperature=0.0,
    safety_settings = [
        {"category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, "threshold" : HarmBlockThreshold.BLOCK_LOW_AND_ABOVE}
    ]
)

chat = client.chats.create(model="models/gemini-2.5-flash", config=general_config)

# Global variable to track RAG usage
use_rag_enabled = False

def response(message, history):
    if not message:
        yield ""
        return

    entry = []
    text = message 

    if text:
        if use_rag_enabled:
            similar_docs = vectorstore.similarity_search(text, k=3)
            context_texts = "\n\n".join([f"Example {i+1} (Label: {doc.metadata['label']}): {doc.page_content}" for i, doc in enumerate(similar_docs)])
            print(f"RAG Context Retrieved:\n{context_texts}")
            text = f"Context:\n{context_texts}\n\nQuestion: {text}"
        entry.append(text)

    answer = ""

    try:
        stream = chat.send_message_stream(entry)

        for chunk in stream:
            if getattr(chunk, "candidates", None):
                if chunk.candidates[0].safety_ratings:
                    block = False
                    for rating in chunk.candidates[0].safety_ratings:
                        if getattr(rating, "blocked", False):
                            block = True
                            break
                    if block:
                        yield "Sorry I can't help you with that!"
                        break
                for part in chunk.candidates[0].content.parts:
                    if getattr(part, "text", None):
                        answer += part.text
                        yield answer
    except Exception as e:
        yield f"ERROR: {str(e)}"
        
def toggle_rag():
    global use_rag_enabled
    use_rag_enabled = not use_rag_enabled
    if use_rag_enabled:
        return "🔍 Disable RAG"
    else:
        return "🔍 Enable RAG"

with gr.Blocks() as demo:
    
    with gr.Row():
        gr.Markdown("# 🏛️ Your Personal TOS Expert")
        rag_button = gr.Button(
            "🔍 Enable RAG", 
            variant="secondary"
        )

    chatbot = gr.ChatInterface(
        fn=response,
        title=""
    )
    
    rag_button.click(
        toggle_rag,
        outputs=[rag_button]
    )

if __name__ == "__main__":
    demo.launch(share=True)