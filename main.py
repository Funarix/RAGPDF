#Bibliotecas necessárias para o funcionamento do sistema.   
#pip install python-dotenv langchain langchain-openai langchain-community langchain-chroma chromadb openai pypdf

from langchain_chroma.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv  

load_dotenv() 


CAMINHO_DB = "db"

prompt_template = """

Responda pergunta do usuário:
{pergunta}

com base nessas informações:
{base_conhecimento}

Se você não encontrar a resposta para a pergunta do usuário nessas informações, 
responda não sei te dizer isso"""


def perguntar():

    pergunta = input("Escreva sua pergunta: ")

    funcao_embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embedding)

    resultados = db.similarity_search_with_relevance_scores(pergunta, k=3)

    if len(resultados) == 0 or resultados[0][1] < 0.3:
        print("Não consegui encontrar nenhuma informação relevante na base de dados...")
        return
    
    textos_resultado = []
    
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultado.append(texto)

    base_conhecimento = "\n\n----\n\n".join(textos_resultado)

    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"pergunta": pergunta, "base_conhecimento": base_conhecimento})

    
    modelo = ChatGroq(model="llama-3.3-70b-versatile")
    resposta = modelo.invoke(prompt)
    print(resposta.content)

perguntar()