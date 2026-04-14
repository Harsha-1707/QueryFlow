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
            persist_directory="./chroma_db",
            collection_metadata={"hnsw:space": "cosine"}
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
        
        return prompt | self.llm | StrOutputParser()

    def query(self, question):
        if not self.retriever or not self.vector_store:
            return {"answer": "Retriever not initialized. Please load documents first.", "confidence": 0.0}
        
        # Retrieval with scores
        docs_with_scores = self.vector_store.similarity_search_with_relevance_scores(question, k=3)
        
        if not docs_with_scores:
            return {"answer": "Information not found in synchronized knowledge base.", "confidence": 0.0}

        # Calculate average confidence score
        # Chroma relevance scores are usually between 0 and 1
        avg_score = sum(score for _, score in docs_with_scores) / len(docs_with_scores)
        
        context = "\n\n".join(doc.page_content for doc, _ in docs_with_scores)
        
        chain = self.get_chain()
        answer = chain.invoke({"context": context, "question": question})
        
        return {
            "answer": answer,
            "confidence": max(0.0, min(1.0, avg_score)),
            "retrieved_docs": [doc.page_content for doc, _ in docs_with_scores]
        }
