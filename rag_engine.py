import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

# These two imports are now housed inside langchain_classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Load the keys from our hidden .env file
load_dotenv()

class EnterpriseRAG:
    def __init__(self):
        self.data_dir = "./docs"
        self.db_dir = "./chroma_db"
        
        # This converts text words into math numbers (vectors)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # This is our brain center (the LLM)
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.vector_store = None

    def ingest_documents(self):
        """Reads PDFs, cuts them into sentences, and saves them to our database."""
        # 1. Read all files inside our /docs folder
        loader = PyPDFDirectoryLoader(self.data_dir)
        documents = loader.load()
        
        # 2. Slice text into chunks of 1000 characters so the model can digest it easily
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # 3. Create our local Chroma database and store our chunks
        self.vector_store = Chroma.from_documents(
            documents=chunks, 
            embedding=self.embeddings, 
            persist_directory=self.db_dir
        )
        return f"Process finished: Successfully indexed {len(chunks)} text chunks."

    def query(self, user_question: str):
        """Finds matching context and gets a smart answer from the LLM."""
        # If the database isn't loaded in memory yet, open it from the local folder
        if not self.vector_store:
            self.vector_store = Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)
            
        # Set up a retriever that fetches the top 3 closest matching chunks to our question
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        # Instruct the AI how to behave (Strict Enterprise Guardrails)
        system_prompt = (
            "You are a helpful enterprise assistant. Use the following pieces of context to answer "
            "the user's question. If you do not know the answer based on the context, say exactly: "
            "'I cannot find the answer in the provided documents.' Do not make up answers.\n\n"
            "Context:\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # Chain everything together: Context + Question -> LLM -> Output
        document_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(retriever, document_chain)
        
        response = rag_chain.invoke({"input": user_question})
        return response["answer"]