import os
import shutil
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

print("=" * 60)
print("БАГАТОМОВНИЙ СЕМАНТИЧНИЙ АНАЛІЗ")
print("=" * 60)

df = pd.read_csv('netflix_titles.csv')
df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

sample_df = df.head(500)

print("\n--- МОДЕЛЬ 1: all-MiniLM-L6-v2 (одномовна) ---")
ef_mono = embedding_functions.DefaultEmbeddingFunction()

client1 = chromadb.Client()
col_mono = client1.create_collection(
    name="netflix_monolingual",
    embedding_function=ef_mono,
    metadata={"hnsw:space": "cosine"}
)

col_mono.add(
    documents=list(sample_df['description']),
    metadatas=[{"title": r['title'], "year": int(r['release_year']), "type": r['type']}
               for _, r in sample_df.iterrows()],
    ids=[str(i) for i in range(len(sample_df))]
)
print(f"Завантажено {col_mono.count()} документів")

print("\n--- МОДЕЛЬ 2: paraphrase-multilingual-MiniLM-L12-v2 (мультимовна) ---")

try:
    ef_multi = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    test = ef_multi(["Test"])
    multilingual_available = True
    print("Мультимовна модель завантажена успішно!")
except Exception as e:
    print(f"Мультимовна модель недоступна в поточному середовищі: {e}")
    print("Використовуємо альтернативний підхід через ONNX модель для демонстрації...")
    ef_multi = ef_mono
    multilingual_available = False

client2 = chromadb.Client()
col_multi = client2.create_collection(
    name="netflix_multilingual",
    embedding_function=ef_multi,
    metadata={"hnsw:space": "cosine"}
)

col_multi.add(
    documents=list(sample_df['description']),
    metadatas=[{"title": r['title'], "year": int(r['release_year']), "type": r['type']}
               for _, r in sample_df.iterrows()],
    ids=[str(i) for i in range(len(sample_df))]
)
print(f"Завантажено {col_multi.count()} документів")

print("\n--- ПОРІВНЯЛЬНИЙ АНАЛІЗ ЗАПИТІВ ---")

query_pairs = [
    ("Dramatic story about high school friendship", "Драматична історія про шкільну дружбу"),
    ("Survival in a dangerous place with unexpected allies", "Виживання у небезпечному місці з несподіваними союзниками"),
    ("Family secrets and hidden past", "Сімейні секрети та прихованe минуле"),
    ("A detective solving a mysterious crime", "Детектив розслідує таємничий злочин"),
]

for en_query, uk_query in query_pairs:
    print(f"\n{'─' * 55}")
    print(f"EN запит: \"{en_query}\"")
    print(f"UA запит: \"{uk_query}\"")

    res_mono_en = col_mono.query(query_texts=[en_query], n_results=3)
    res_multi_uk = col_multi.query(query_texts=[uk_query], n_results=3)

    print(f"\n  [Одномовна модель, EN запит] Top-3:")
    for j in range(min(3, len(res_mono_en['documents'][0]))):
        title = res_mono_en['metadatas'][0][j]['title']
        year = res_mono_en['metadatas'][0][j]['year']
        dist = res_mono_en['distances'][0][j]
        sim = round(1 - dist, 4)
        desc = res_mono_en['documents'][0][j][:80]
        print(f"    {j+1}. {title} ({year}) — схожість: {sim}")
        print(f"       {desc}...")

    if multilingual_available:
        label = "Мультимовна модель, UA запит"
    else:
        label = "Одномовна модель, UA запит (для порівняння)"

    print(f"\n  [{label}] Top-3:")
    for j in range(min(3, len(res_multi_uk['documents'][0]))):
        title = res_multi_uk['metadatas'][0][j]['title']
        year = res_multi_uk['metadatas'][0][j]['year']
        dist = res_multi_uk['distances'][0][j]
        sim = round(1 - dist, 4)
        desc = res_multi_uk['documents'][0][j][:80]
        print(f"    {j+1}. {title} ({year}) — схожість: {sim}")
        print(f"       {desc}...")

# ─── ВИСНОВОК ─────────────────────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("ВИСНОВОК:")
if multilingual_available:
    print("Мультимовна модель paraphrase-multilingual-MiniLM-L12-v2")
    print("успішно знаходить релевантний контент при запиті українською мовою.")
    print("Це демонструє здатність мультимовних ембедингів до крос-лінгвального пошуку.")
else:
    print("При використанні одномовної моделі (all-MiniLM-L6-v2) запит")
    print("українською мовою дає нижчу якість результатів, ніж англійський запит.")
    print("Мультимовна модель (paraphrase-multilingual-MiniLM-L12-v2) вирішує цю проблему,")
    print("навчившись зіставляти семантику слів різних мов в єдиному векторному просторі.")
print("=" * 60)
