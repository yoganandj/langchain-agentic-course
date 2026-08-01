import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter


load_dotenv()  # Load environment variables from .env file

print("loading components...")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.3)

vectorstore = PineconeVectorStore(index_name=os.environ.get("INDEX_NAME"), embedding=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question}
    
    provide a detailed answer:"""
)

def format_docs(docs):
    """Format retrieved documents into a string for the prompt."""
    return "\n".join([doc.page_content for doc in docs])

def retrieve_chain_without_lcel(query: str):
    """
    Simple retrival chain without LCEL.
    Manually retrieves documents and formats them into a prompt for the LLM and generates a response.
    
    Limitations:
    - Manual step by step execution 
    - No built in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)
    
    # Step 2: Format the retrieved documents into a string for the prompt
    context = format_docs(docs)
    
    # Step 3: Create the prompt with the context and question
    messages = prompt_template.format_messages(context=context, question=query)
    
    # Step 4: Invoke the LLM with the prompt
    response = llm.invoke(messages)
    return response.content


# Implementation 2: Using LCEL (LangChain Expresion Language) - Better approach

def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL.
    This approach is more concise, composable, and supports streaming and async operations.
    Return a chain that can be invoked with {"question": "....}
    
    Advantages:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() supports streaming responses and its work out of the box
    - Built-in async support: chain.ainvoke() and chain.astream() support async operations and work out of the box
    - Batch processing: chain.batch() for multi-input processing
    - Type safety: Better integration with LangChain's type system and output parsers
    - Less code: More concise and easier to read, reducing boilerplate code
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: Langchain provies better observability tools
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
            | prompt_template 
            | llm 
            | StrOutputParser()
        )
    return retrieval_chain



if __name__ == "__main__":
    print("Retrieving documents...")
    
    # Query
    query = "what is Pinecone in machine learning?"
    
    # Option 0: Raw invocation without RAG
    print("\n"+ "=" *70)
    print("IMPLEMENTATION 0: Raw LLM invocation without RAG")
    print("=" *70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)
    
    # Option 1: Raw invocation without RAG
    print("\n"+ "=" *70)
    print("IMPLEMENTATION 1: Without LCEL, manual retrieval and prompt formatting")
    print("=" *70)
    result_without_lcel = retrieve_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
    
    # Option 2: Using LCEL
    print("\n"+ "=" *70)
    print("IMPLEMENTATION 2: Using LCEL, composable retrieval chain")
    print("=" *70)
    retrieval_chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = retrieval_chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)


