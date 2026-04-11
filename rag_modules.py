import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

class RAGPipeline:
    def __init__(self, model_name="mistral-tiny"):
        self.api_key = os.getenv("MISTRAL_API_KEY")
        self.llm = ChatMistralAI(model=model_name, mistral_api_key=self.api_key)
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        self.vector_store = None
        self.retriever = None

    def initialize_vector_store(self, documents):
        splits = self.text_splitter.split_documents(documents)
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

    def get_chain(self):
        template = """You are QueryFlow Pro, a high-precision Intelligence Assistant. 
Analyze the following context fragments and provide a concise, professional answer to the user's question.

Strict Guidelines:
1. Base your answer ONLY on the provided context.
2. If the context does not contain the answer, explicitly state: "Information not found in synchronized knowledge base."
3. Use bullet points for structured data where appropriate for clarity.

Context:
{context}

Question: {question}

Analysis & Answer:"""
        prompt = ChatPromptTemplate.from_template(template)
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return rag_chain

    def query(self, question):
        if not self.retriever:
            return "Retriever not initialized. Please load documents first."
        chain = self.get_chain()
        return chain.invoke(question)
