import os
import shutil
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

print("=" * 60)
print("БАЗОВИЙ RAG-ПАЙПЛАЙН")
print("=" * 60)

try:
    df = pd.read_csv('netflix_titles.csv')
except FileNotFoundError:
    print("Помилка: Файл netflix_titles.csv не знайдено.")
    raise

df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

print("\n--- СТАТИСТИЧНИЙ АНАЛІЗ ДАТАСЕТУ ---")
print(f"Загальна кількість записів: {len(df)}")
print(f"\nЧислові характеристики:")
print(df[['release_year']].describe().to_string())
print(f"\nРозподіл по типах контенту:")
print(df['type'].value_counts().to_string())
print(f"\nТоп-5 країн за кількістю контенту:")
print(df['country'].value_counts().head(5).to_string())
print(f"\nРейтинги (топ-5):")
print(df['rating'].value_counts().head(5).to_string())
print(f"\nСередня довжина опису (символів): {df['description'].str.len().mean():.1f}")
print(f"Мін. довжина опису: {df['description'].str.len().min()}")
print(f"Макс. довжина опису: {df['description'].str.len().max()}")

print("\n--- РОЗГОРТАННЯ ВЕКТОРНОГО СХОВИЩА ---")

class ChromaONNXEmbeddings:
    """Обгортка DefaultEmbeddingFunction для сумісності з LangChain."""
    def __init__(self):
        self._ef = embedding_functions.DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return self._ef(texts)

    def embed_query(self, text):
        return self._ef([text])[0]

embeddings = ChromaONNXEmbeddings()
print("Модель: all-MiniLM-L6-v2 (ONNX) — розмірність векторів: 384")

persist_directory = "./netflix_db_langchain"
if os.path.exists(persist_directory):
    shutil.rmtree(persist_directory)

sample_df = df.head(1000)

docs = []
for _, row in sample_df.iterrows():
    metadata = {
        "title": str(row['title']),
        "year": int(row['release_year']),
        "type": str(row.get('type', 'Unknown')),
        "director": str(row.get('director', '')),
        "rating": str(row.get('rating', ''))
    }
    docs.append(Document(page_content=row['description'], metadata=metadata))

print(f"Підготовлено {len(docs)} унікальних документів")
print("Завантаження у векторне сховище ChromaDB...")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_metadata={"hnsw:space": "cosine"}
)

count = vectorstore._collection.count()
print(f"Валідація: у базі {count} об'єктів (очікувалось {len(docs)})")
assert count == len(docs), "Кількість не співпадає!"
print("Валідація пройшла успішно!")

print("\n--- СЕМАНТИЧНИЙ ПОШУК TOP-K ---")

queries = [
    "Dramatic story about high school friendship and secrets",
    "Survival in a dangerous environment with unexpected allies",
    "Family drama with hidden past and emotional revelations",
]

for query in queries:
    print(f"\nЗапит: \"{query}\"")
    results = vectorstore.similarity_search_with_score(query, k=3)
    print(f"{'#':<3} | {'Назва':<30} | {'Схожість':<10} | {'Рік':<6} | {'Тип'}")
    print("-" * 70)
    for i, (doc, score) in enumerate(results, 1):
        similarity = round(1 - score, 4)
        title = doc.metadata.get('title', 'N/A')
        year = doc.metadata.get('year', 'N/A')
        content_type = doc.metadata.get('type', 'N/A')
        print(f"{i:<3} | {title[:30]:<30} | {similarity:<10} | {year:<6} | {content_type}")
        print(f"    Опис: {doc.page_content[:100]}...")

print("\n--- ГІБРИДНИЙ ПОШУК: СЕМАНТИКА + ФІЛЬТР ПО МЕТАДАНИХ ---")
query = "Dramatic story about high school friendship and secrets"
print(f"Запит: \"{query}\"")
print("Фільтр: тільки фільми після 2010 року\n")

filtered_results = vectorstore.similarity_search_with_score(
    query,
    k=3,
    filter={"year": {"$gt": 2010}}
)

for doc, score in filtered_results:
    similarity = round(1 - score, 4)
    print(f"Знайдено (після 2010): {doc.metadata['title']} ({doc.metadata['year']}) — схожість: {similarity}")
    print(f"  Опис: {doc.page_content[:100]}...")

print("\n" + "=" * 60)
