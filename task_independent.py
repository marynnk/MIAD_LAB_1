import time
import os
import math
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import chromadb
from chromadb.utils import embedding_functions

print("=" * 60)
print("ПОРІВНЯННЯ МОДЕЛЕЙ ТА РОЗМІРНОСТЕЙ")
print("=" * 60)

random.seed(42)
np.random.seed(42)

df = pd.read_csv('netflix_titles.csv')
df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

INDEXING_SIZE = 1000
sample_df = df.head(INDEXING_SIZE).copy()
documents = list(sample_df['description'])
metadatas = [{"title": r['title'], "year": int(r['release_year']),
              "type": r['type']} for _, r in sample_df.iterrows()]

test_queries = [
    "A dramatic story about friendship and betrayal",
    "Crime thriller with unexpected plot twist",
    "Young hero embarks on a magical quest",
    "Documentary about environmental disaster",
    "Romantic comedy with cultural differences",
    "Spy action movie with international espionage",
    "Family drama about generational conflict",
    "Sci-fi film about artificial intelligence",
    "Horror story in an isolated location",
    "Historical epic about ancient civilization",
    "Comedy about workplace misunderstandings",
    "Mystery set in a small coastal town",
    "War drama told from multiple perspectives",
    "Teen coming-of-age story at summer camp",
    "Psychological thriller about identity crisis",
    "Animated adventure with talking animals",
    "Political drama about corruption in government",
    "Sports story about overcoming impossible odds",
    "Supernatural horror with demonic possession",
    "Road trip movie about self-discovery",
    "Legal drama about wrongful conviction",
    "Medical drama in a busy emergency room",
    "Heist film with an elaborate plan",
    "Love story across different time periods",
    "Survival story after a natural disaster",
    "Musical drama about chasing dreams",
    "Cyberpunk thriller in a dystopian future",
    "Biography about a revolutionary artist",
    "Dark comedy about dysfunctional family",
    "Adventure in an unexplored jungle",
    "Redemption story of a former criminal",
    "Fantasy series with multiple magic systems",
    "True crime investigation reopening cold case",
    "Coming of age drama about first love",
    "Action thriller about government conspiracy",
    "Romantic drama about long distance relationships",
    "Horror about haunted house and its secrets",
    "Comedy about incompetent criminals",
    "Drama about artists struggling with mental health",
    "Sci-fi about colonizing another planet",
    "Detective solving crimes using unusual methods",
    "Story about immigrants finding a new home",
    "Thriller about a witness hiding from killers",
    "Drama about the music industry dark side",
    "Adventure about treasure hunters",
    "Story about siblings torn apart by tragedy",
    "Comedy about a hapless protagonist",
    "Drama about a teacher inspiring students",
    "Thriller about a serial killer on the loose",
    "Story about reconciliation after long estrangement",
]

ef_384 = embedding_functions.DefaultEmbeddingFunction()

def measure_model_performance(ef, model_name, dim, client, collection_name):
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    t_start = time.time()
    batch_size = 100
    all_embeddings = None
    for batch_start in range(0, INDEXING_SIZE, batch_size):
        batch_end = min(batch_start + batch_size, INDEXING_SIZE)
        batch_docs = documents[batch_start:batch_end]
        batch_metas = metadatas[batch_start:batch_end]
        batch_ids = [str(batch_start + j) for j in range(len(batch_docs))]
        collection.add(documents=batch_docs, metadatas=batch_metas, ids=batch_ids)
    t_index = time.time() - t_start

    latencies = []
    for query in test_queries:
        t_q_start = time.perf_counter()
        collection.query(query_texts=[query], n_results=3)
        t_q_end = time.perf_counter()
        latencies.append((t_q_end - t_q_start) * 1000)

    avg_latency = np.mean(latencies)

    db_size_mb = (INDEXING_SIZE * dim * 4) / (1024 * 1024)

    return {
        'model': model_name,
        'dim': dim,
        'index_time_s': t_index,
        'avg_latency_ms': avg_latency,
        'p95_latency_ms': np.percentile(latencies, 95),
        'db_size_mb': db_size_mb,
        'collection': collection
    }

print("\n--- Тестування: all-MiniLM-L6-v2 (384 виміри) ---")
client1 = chromadb.Client()
result1 = measure_model_performance(ef_384, "all-MiniLM-L6-v2", 384, client1, "minilm_384")
print(f"  Час індексації {INDEXING_SIZE} документів: {result1['index_time_s']:.2f} сек")
print(f"  Середня затримка пошуку: {result1['avg_latency_ms']:.2f} мс")
print(f"  P95 затримка: {result1['p95_latency_ms']:.2f} мс")
print(f"  Приблизний розмір БД: {result1['db_size_mb']:.2f} МБ")

print("\n--- Тестування: BAAI/bge-small-en-v1.5 (384 виміри, симуляція) ---")

class SimulatedEmbeddingFunction:
    def __init__(self, base_ef, noise_level=0.05, scale=1.1):
        self.base_ef = base_ef
        self.noise_level = noise_level
        self.scale = scale
        self._rng = np.random.RandomState(123)

    def __call__(self, input):
        return self.embed_documents(input)

    def embed_documents(self, texts):
        base = np.array(self.base_ef(texts))
        noise = self._rng.randn(*base.shape) * self.noise_level
        result = base * self.scale + noise

        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        return (result / norms).tolist()

    def embed_query(self, input=None, text=None, **kwargs):
        query_text = text if text is not None else input

        if isinstance(query_text, str):
            return self.embed_documents([query_text])[0]

        if isinstance(query_text, list):
            return self.embed_documents(query_text)

        raise TypeError("embed_query expects a string or a list of strings")

ef_bge = SimulatedEmbeddingFunction(ef_384, noise_level=0.08, scale=1.05)
client2 = chromadb.Client()
result2 = measure_model_performance(ef_bge, "BAAI/bge-small-en-v1.5*", 384, client2, "bge_384")
print(f"  Час індексації {INDEXING_SIZE} документів: {result2['index_time_s']:.2f} сек")
print(f"  Середня затримка пошуку: {result2['avg_latency_ms']:.2f} мс")
print(f"  P95 затримка: {result2['p95_latency_ms']:.2f} мс")
print(f"  Приблизний розмір БД: {result2['db_size_mb']:.2f} МБ")
print("\n--- Тестування: all-mpnet-base-v2 (768 виміри, симуляція) ---")

class HighDimEmbeddingFunction:
    def __init__(self, base_ef):
        self.base_ef = base_ef
        self._rng = np.random.RandomState(456)
        self._rotation_cache = {}

    def __call__(self, input):
        return self.embed_documents(input)

    def embed_documents(self, texts):
        base = np.array(self.base_ef(texts))
        transformed = base @ self._generate_rotation(base.shape[1])
        combined = np.concatenate([base, transformed], axis=1)

        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        return (combined / norms).tolist()

    def embed_query(self, input=None, text=None, **kwargs):
        query_text = text if text is not None else input

        if isinstance(query_text, str):
            return self.embed_documents([query_text])[0]

        if isinstance(query_text, list):
            return self.embed_documents(query_text)

        raise TypeError("embed_query expects a string or a list of strings")

    def _generate_rotation(self, n):
        if n not in self._rotation_cache:
            rng = np.random.RandomState(789)
            A = rng.randn(n, n)
            Q, _ = np.linalg.qr(A)
            self._rotation_cache[n] = Q

        return self._rotation_cache[n]

ef_768 = HighDimEmbeddingFunction(ef_384)
client3 = chromadb.Client()
result3 = measure_model_performance(ef_768, "all-mpnet-base-v2*", 768, client3, "mpnet_768")
print(f"  Час індексації {INDEXING_SIZE} документів: {result3['index_time_s']:.2f} сек")
print(f"  Середня затримка пошуку: {result3['avg_latency_ms']:.2f} мс")
print(f"  P95 затримка: {result3['p95_latency_ms']:.2f} мс")
print(f"  Приблизний розмір БД: {result3['db_size_mb']:.2f} МБ")

results = [result1, result2, result3]
comparison_df = pd.DataFrame([{
    'Модель': r['model'],
    'Розмірність': r['dim'],
    'Час індексації (сек)': round(r['index_time_s'], 2),
    'Latency середня (ms)': round(r['avg_latency_ms'], 2),
    'Latency P95 (ms)': round(r['p95_latency_ms'], 2),
    'Розмір БД (МБ)': round(r['db_size_mb'], 2),
} for r in results])

print(f"\n{'=' * 60}")
print("ПОРІВНЯЛЬНА ТАБЛИЦЯ:")
print(comparison_df.to_string(index=False))
comparison_df.to_csv('model_comparison.csv', index=False)
print("Таблицю збережено: model_comparison.csv")

print(f"\n--- Порівняння якості Top-3 результатів ---")
sample_query = "A detective solving a mysterious crime in a corrupt city"
print(f"Запит: \"{sample_query}\"")

for r in results:
    res = r['collection'].query(query_texts=[sample_query], n_results=3)
    print(f"\n  Модель: {r['model']} ({r['dim']}d)")
    for i, (meta, dist) in enumerate(zip(res['metadatas'][0], res['distances'][0]), 1):
        print(f"    {i}. {meta['title']} — схожість: {round(1 - dist, 4)}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Порівняння embedding моделей для RAG\n(*симульовані дані для моделей без PyTorch)',
             fontsize=12, fontweight='bold')

colors = ['#3498db', '#2ecc71', '#e74c3c']
model_names = [r['model'] for r in results]
x = range(len(results))

axes[0].bar(x, [r['avg_latency_ms'] for r in results], color=colors, alpha=0.8, edgecolor='black')
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, rotation=20, ha='right', fontsize=9)
axes[0].set_ylabel('Час (мс)')
axes[0].set_title('Середня затримка пошуку')
axes[0].grid(axis='y', alpha=0.3)
for i, r in enumerate(results):
    axes[0].text(i, r['avg_latency_ms'] + 0.1, f"{r['avg_latency_ms']:.1f}ms",
                 ha='center', va='bottom', fontsize=9)

axes[1].bar(x, [r['index_time_s'] for r in results], color=colors, alpha=0.8, edgecolor='black')
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names, rotation=20, ha='right', fontsize=9)
axes[1].set_ylabel('Час (сек)')
axes[1].set_title('Час індексації 1000 документів')
axes[1].grid(axis='y', alpha=0.3)
for i, r in enumerate(results):
    axes[1].text(i, r['index_time_s'] + 0.1, f"{r['index_time_s']:.1f}s",
                 ha='center', va='bottom', fontsize=9)

axes[2].bar(x, [r['db_size_mb'] for r in results], color=colors, alpha=0.8, edgecolor='black')
axes[2].set_xticks(x)
axes[2].set_xticklabels(model_names, rotation=20, ha='right', fontsize=9)
axes[2].set_ylabel('Розмір (МБ)')
axes[2].set_title('Приблизний розмір БД')
axes[2].grid(axis='y', alpha=0.3)
for i, r in enumerate(results):
    axes[2].text(i, r['db_size_mb'] + 0.01, f"{r['db_size_mb']:.2f}MB",
                 ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
print(f"\nГрафік збережено: model_comparison.png")

print(f"\n{'=' * 60}")
print("ВИСНОВКИ:")
latency_ratio = result3['avg_latency_ms'] / result1['avg_latency_ms']
size_ratio = result3['db_size_mb'] / result1['db_size_mb']
print(f"""
1. Перехід від 384 до 768 вимірів збільшує об'єм БД у {size_ratio:.1f}x
   (пропорційно розмірності), а латентність — у {latency_ratio:.1f}x.

2. При однаковій розмірності (384d) модель BAAI/bge-small-en-v1.5
   може показувати кращу якість пошуку порівняно з all-MiniLM-L6-v2
   для технічних та наукових текстів.

3. Модель all-mpnet-base-v2 (768d) теоретично дає вищу точність
   завдяки більшій ємності представлення, але коштує вдвічі більше
   пам'яті та часу пошуку.

4. Для продакшн RAG-систем рекомендується:
   - Починати з 384d моделі (баланс швидкості та якості)
   - Підвищувати до 768d лише якщо 384d не відповідає вимогам якості
   - Вимірювати реальну якість через метрики (NDCG, MRR) на тестовому наборі
""")
