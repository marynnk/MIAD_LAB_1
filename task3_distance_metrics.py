import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

print("=" * 60)
print("ПОРІВНЯННЯ МЕТРИК ВІДСТАНІ")
print("=" * 60)

df = pd.read_csv('netflix_titles.csv')
df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

sample_df = df.head(300)
ef = embedding_functions.DefaultEmbeddingFunction()

documents = list(sample_df['description'])
metadatas = [
    {"title": r['title'], "year": int(r['release_year']), "type": r['type'],
     "director": str(r.get('director', ''))}
    for _, r in sample_df.iterrows()
]
ids = [str(i) for i in range(len(sample_df))]

print("\nОбчислення ембедингів для всіх документів...")
embeddings_list = ef(documents)
print(f"Вектори обчислено. Розмірність: {len(embeddings_list[0])}")

print("\nСтворення колекцій з різними метриками...")

client = chromadb.Client()

metrics = {
    "l2": "Евклідова відстань (L2)",
    "cosine": "Косинусна схожість",
    "ip": "Внутрішній добуток (Inner Product)"
}

collections = {}
for metric, description in metrics.items():
    col = client.create_collection(
        name=f"netflix_{metric}",
        embedding_function=ef,
        metadata={"hnsw:space": metric}
    )
    col.add(documents=documents, metadatas=metadatas, ids=ids,
            embeddings=embeddings_list)
    collections[metric] = col
    print(f"  ✓ Колекція '{metric}' ({description}): {col.count()} документів")

print("\n--- ПОРІВНЯЛЬНИЙ АНАЛІЗ TOP-5 ---")

test_queries = [
    "A detective solving a mysterious crime in a corrupt city",
    "Young people falling in love and overcoming family opposition",
    "Science fiction adventure in outer space",
]

for query in test_queries:
    print(f"\n{'═' * 60}")
    print(f"Запит: \"{query}\"")
    print('═' * 60)

    results_by_metric = {}
    for metric in ["l2", "cosine", "ip"]:
        res = collections[metric].query(query_texts=[query], n_results=5)
        results_by_metric[metric] = res

    print(f"\n{'#':<3} | {'L2 (Евклідова)':<35} | {'Cosine (Косинусна)':<35} | {'IP (Inner Product)':<35}")
    print("-" * 115)

    for rank in range(5):
        row_parts = [f"{rank+1:<3}"]
        for metric in ["l2", "cosine", "ip"]:
            res = results_by_metric[metric]
            if rank < len(res['documents'][0]):
                title = res['metadatas'][0][rank]['title']
                dist = res['distances'][0][rank]
                row_parts.append(f"{title[:28]:<28} [{dist:.4f}]")
            else:
                row_parts.append(" " * 35)
        print(" | ".join(row_parts))

    titles_sets = {}
    for metric in ["l2", "cosine", "ip"]:
        res = results_by_metric[metric]
        titles_sets[metric] = set(r['title'] for r in res['metadatas'][0])

    print(f"\nПеретин результатів:")
    print(f"  L2 ∩ Cosine:    {titles_sets['l2'] & titles_sets['cosine']}")
    print(f"  L2 ∩ IP:        {titles_sets['l2'] & titles_sets['ip']}")
    print(f"  Cosine ∩ IP:    {titles_sets['cosine'] & titles_sets['ip']}")
    print(f"  Всі три разом:  {titles_sets['l2'] & titles_sets['cosine'] & titles_sets['ip']}")

print(f"\n{'=' * 60}")
print("ТЕОРЕТИЧНЕ ОБҐРУНТУВАННЯ РІЗНИЦЬ:")
print("=" * 60)
print("""
1. L2 (Евклідова відстань):
   - Вимірює абсолютну відстань між кінцями векторів у просторі.
   - Залежить від довжини (норми) вектора — довші тексти мають
     вищу норму і можуть отримати більшу L2-відстань навіть при
     схожому змісті.
   - Формула: d(A,B) = √Σ(Aᵢ - Bᵢ)²

2. Cosine (Косинусна схожість):
   - Вимірює КУТ між векторами, незалежно від їх довжини.
   - Ідеальна для текстів різної довжини — нормалізує вектори.
   - Діапазон: [-1, 1], де 1 = повна схожість.
   - Формула: sim(A,B) = (A·B) / (||A|| × ||B||)
   - Рекомендована для семантичного пошуку тексту!

3. IP (Внутрішній добуток):
   - Враховує і кут, і довжину векторів одночасно.
   - Без нормалізації привілейовує довші вектори (більші норми).
   - Корисно коли довжина документа є ознакою його важливості.
   - Формула: sim(A,B) = Σ(Aᵢ × Bᵢ)

""")
