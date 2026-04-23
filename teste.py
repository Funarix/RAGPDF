from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

# Testar especificamente o endpoint de embeddings
response = client.embeddings.create(
    input="teste de embedding",
    model="text-embedding-3-small"
)

print("Embedding gerado com sucesso!")
print(f"Dimensões: {len(response.data[0].embedding)}")