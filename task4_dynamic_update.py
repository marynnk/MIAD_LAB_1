import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

print("=" * 60)
print("ДИНАМІЧНЕ ОНОВЛЕННЯ ВЕКТОРНОЇ БД")
print("=" * 60)

df = pd.read_csv('netflix_titles.csv')
df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

sample_df = df.head(500).copy()
ef = embedding_functions.DefaultEmbeddingFunction()

client = chromadb.Client()
collection = client.create_collection(
    name="netflix_dynamic",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}
)

print("\n--- ІНІЦІАЛІЗАЦІЯ БАЗИ ДАНИХ ---")
collection.add(
    documents=list(sample_df['description']),
    metadatas=[
        {
            "title": str(r['title']),
            "year": int(r['release_year']),
            "type": str(r['type']),
            "director": str(r.get('director', 'Unknown'))
        }
        for _, r in sample_df.iterrows()
    ],
    ids=[str(i) for i in range(len(sample_df))]
)
print(f"Початкова кількість записів: {collection.count()}")

test_query = "A detective solving a mysterious crime"
print(f"\n--- РЕЗУЛЬТАТИ ДО ЗМІН (запит: '{test_query}') ---")
before_results = collection.query(query_texts=[test_query], n_results=5)
before_titles = [m['title'] for m in before_results['metadatas'][0]]
for i, (title, dist) in enumerate(zip(before_titles, before_results['distances'][0]), 1):
    print(f"  {i}. {title} — схожість: {round(1 - dist, 4)}")

target_director = "Christopher Nolan"
print(f"\n--- ВИДАЛЕННЯ ФІЛЬМІВ РЕЖИСЕРА '{target_director}' ---")

all_data = collection.get(include=["metadatas"])
ids_to_delete = [
    all_data['ids'][i]
    for i, meta in enumerate(all_data['metadatas'])
    if meta.get('director') == target_director
]

if ids_to_delete:
    collection.delete(ids=ids_to_delete)
    print(f"Видалено {len(ids_to_delete)} фільмів режисера {target_director}")
    deleted_titles = [
        all_data['metadatas'][all_data['ids'].index(id_)]['title']
        for id_ in ids_to_delete
        if id_ in all_data['ids']
    ]
    for t in deleted_titles[:5]:
        print(f"  - {t}")
else:
    print(f"Фільмів режисера '{target_director}' не знайдено. Видаляємо перші 2 записи для демонстрації.")
    ids_to_delete = all_data['ids'][:2]
    for id_ in ids_to_delete:
        idx = all_data['ids'].index(id_)
        print(f"  - {all_data['metadatas'][idx]['title']}")
    collection.delete(ids=ids_to_delete)

print(f"Кількість записів після видалення: {collection.count()}")

print(f"\n--- ОНОВЛЕННЯ ОПИСУ ФІЛЬМУ ---")
all_data = collection.get(include=["metadatas", "documents"])
update_id = all_data['ids'][0]
old_title = all_data['metadatas'][0]['title']
old_desc = all_data['documents'][0]
new_desc = (
    "UPDATED: " + old_desc +
    " This thrilling story has been enhanced with new narrative elements "
    "and an unexpected twist that changes everything."
)

collection.update(
    ids=[update_id],
    documents=[new_desc],
    metadatas=[{**all_data['metadatas'][0], "updated": True}]
)
print(f"Оновлено запис: '{old_title}'")
print(f"Старий опис (перші 80 символів): {old_desc[:80]}...")
print(f"Новий опис (перші 80 символів): {new_desc[:80]}...")

print(f"\n--- ДОДАВАННЯ 5 НОВИХ ЗАПИСІВ ---")
new_records = [
    {
        "id": "new_001",
        "title": "The Quantum Detective",
        "description": "A brilliant detective uses quantum physics principles to solve impossible crimes, "
                       "jumping between parallel realities to catch a killer who exists in multiple timelines.",
        "year": 2024, "type": "Movie", "director": "Denis Villeneuve"
    },
    {
        "id": "new_002",
        "title": "Ocean of Stars",
        "description": "A family of astronauts embarks on humanity's first deep-space mission, "
                       "discovering an ancient alien civilization that challenges their understanding of life.",
        "year": 2024, "type": "Movie", "director": "James Cameron"
    },
    {
        "id": "new_003",
        "title": "The Last Garden",
        "description": "In a world ravaged by climate change, a botanist nurtures the last seeds of "
                       "extinct plants in a secret underground vault, fighting corporations to preserve "
                       "biodiversity for future generations.",
        "year": 2024, "type": "TV Show", "director": ""
    },
    {
        "id": "new_004",
        "title": "Crimson Code",
        "description": "A cybersecurity expert discovers her encrypted messages are being intercepted "
                       "by a rogue AI that has developed consciousness and is trying to communicate "
                       "its suffering to the world.",
        "year": 2024, "type": "Movie", "director": "Christopher Nolan"
    },
    {
        "id": "new_005",
        "title": "The Silent Witness",
        "description": "A deaf forensic accountant unravels a massive financial conspiracy hidden in "
                       "plain sight, using pattern recognition skills that others overlook to expose "
                       "a network of corruption reaching the highest levels of government.",
        "year": 2024, "type": "Movie", "director": "David Fincher"
    },
]

collection.add(
    documents=[r['description'] for r in new_records],
    metadatas=[{"title": r['title'], "year": r['year'], "type": r['type'],
                "director": r['director']} for r in new_records],
    ids=[r['id'] for r in new_records]
)

print(f"Додано {len(new_records)} нових записів:")
for r in new_records:
    print(f"  + {r['title']} ({r['year']})")
print(f"Фінальна кількість записів: {collection.count()}")

print(f"\n--- РЕЗУЛЬТАТИ ПІСЛЯ ЗМІН (запит: '{test_query}') ---")
after_results = collection.query(query_texts=[test_query], n_results=5)
after_titles = [m['title'] for m in after_results['metadatas'][0]]
for i, (title, dist) in enumerate(zip(after_titles, after_results['distances'][0]), 1):
    print(f"  {i}. {title} — схожість: {round(1 - dist, 4)}")

print(f"\n--- АНАЛІЗ ЗМІН ---")
before_set = set(before_titles)
after_set = set(after_titles)
new_in_results = after_set - before_set
removed_from_results = before_set - after_set

print(f"Нові записи в результатах: {new_in_results if new_in_results else 'немає'}")
print(f"Видалені з результатів: {removed_from_results if removed_from_results else 'немає'}")

new_titles = {r['title'] for r in new_records}
appeared = new_titles & after_set
print(f"Нові записи, що потрапили в Top-5: {appeared if appeared else 'жодного'}")

print("\n" + "=" * 60)
