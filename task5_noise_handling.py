import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

print("=" * 60)
print("ОПРАЦЮВАННЯ АНОМАЛІЙ ТА СЕМАНТИЧНОГО ШУМУ")
print("=" * 60)

df = pd.read_csv('netflix_titles.csv')
df = df.dropna(subset=['description']).drop_duplicates(
    subset=['title', 'description']
).reset_index(drop=True)

sample_df = df.head(300)
ef = embedding_functions.DefaultEmbeddingFunction()

client = chromadb.Client()
collection = client.create_collection(
    name="netflix_noise_test",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    documents=list(sample_df['description']),
    metadatas=[{"title": r['title'], "year": int(r['release_year']),
                "type": r['type'], "is_noise": False}
               for _, r in sample_df.iterrows()],
    ids=[str(i) for i in range(len(sample_df))]
)
print(f"Основних документів завантажено: {collection.count()}")

noise_texts = [
    "To make perfect pasta carbonara, boil spaghetti al dente, fry pancetta until crispy, "
    "then mix with eggs, pecorino romano cheese, and black pepper. Never use cream!",
    "Classic beef bourguignon recipe: marinate beef in red wine overnight, sauté with onions "
    "and carrots, add thyme and bay leaves, then slow cook for 3 hours until tender.",
    "For the best chocolate chip cookies, use brown butter for depth of flavor, chill the dough "
    "for 24 hours, and underbake slightly so they remain chewy in the center.",
    "Homemade sourdough bread requires a starter fed with equal parts flour and water daily. "
    "Autolyse the dough for 30 minutes, perform stretch-and-folds every 30 minutes for 4 hours.",
    "Authentic Thai green curry: blend lemongrass, galangal, kaffir lime zest, green chilies, "
    "and shrimp paste into a paste. Fry in coconut cream until fragrant before adding vegetables.",

    "To replace a car alternator: disconnect the battery, remove the serpentine belt, unbolt "
    "the alternator bracket, disconnect the electrical connectors, and install the new unit.",
    "Configuring a Cisco router requires accessing the CLI via console cable. Enter enable mode, "
    "then global configuration mode. Set hostname, configure interfaces with IP addresses and subnet masks.",
    "For waterproofing a basement wall, apply hydraulic cement to active leaks, then coat the "
    "entire surface with crystalline waterproofing compound using a stiff-bristled brush.",
    "Installing a smart thermostat: turn off HVAC power at the breaker, photograph existing wiring, "
    "label each wire, disconnect from old thermostat, connect to new unit following color codes.",
    "To calibrate a 3D printer, level the bed using a piece of paper, set Z-offset precisely, "
    "run a temperature tower print to find optimal settings for each filament type.",
]

noise_ids = [f"noise_{i}" for i in range(len(noise_texts))]
noise_metadata = [{"title": f"NOISE_{i}", "year": 0, "type": "NOISE", "is_noise": True}
                  for i in range(len(noise_texts))]

collection.add(documents=noise_texts, metadatas=noise_metadata, ids=noise_ids)
print(f"Сміттєвих документів додано: {len(noise_texts)}")
print(f"Загальна кількість у базі: {collection.count()}")

print("\n--- ТЕСТУВАННЯ: ЧИ ПОТРАПЛЯЄ ШУМ У TOP-K? ---")

test_queries = [
    ("Абстрактний запит про фільми", "A dramatic film about love and betrayal in a small town"),
    ("Запит про детективів", "Detective investigating a complex murder mystery"),
    ("Запит про пригоди", "Epic adventure with heroes overcoming impossible challenges"),
    ("Запит близький до шуму", "Cooking and preparing food in a special way"),
    ("Технічний запит", "Instructions for fixing and repairing equipment"),
]

noise_appeared_count = 0
total_results = 0

for query_label, query in test_queries:
    print(f"\n[{query_label}]")
    print(f"Запит: \"{query}\"")
    results = collection.query(query_texts=[query], n_results=10)

    noise_in_results = []
    legit_in_results = []

    for i, (meta, dist) in enumerate(zip(results['metadatas'][0], results['distances'][0])):
        sim = round(1 - dist, 4)
        is_noise = meta.get('is_noise', False)
        entry = (i + 1, meta['title'], sim, meta['type'])
        if is_noise:
            noise_in_results.append(entry)
        else:
            legit_in_results.append(entry)

    print(f"  Релевантних результатів у Top-10: {len(legit_in_results)}")
    print(f"  Сміттєвих результатів у Top-10:   {len(noise_in_results)}")

    if noise_in_results:
        noise_appeared_count += 1
        print(f"  !!!  ШУМ ПОТРАПИВ У РЕЗУЛЬТАТИ:")
        for rank, title, sim, noise_type in noise_in_results:
            print(f"    Позиція #{rank}: [{noise_type}] — схожість: {sim}")
            # Показуємо сам текст
            doc_idx = noise_ids.index(
                results['ids'][0][rank - 1]
            ) if results['ids'][0][rank - 1] in noise_ids else -1
            if doc_idx >= 0:
                print(f"    Текст: {noise_texts[doc_idx][:100]}...")
    else:
        print(f" + ШУМ НЕ ПОТРАПИВ у Top-10 для цього запиту")

    top3 = [(results['metadatas'][0][i]['title'], round(1 - results['distances'][0][i], 4))
            for i in range(min(3, len(results['documents'][0])))]
    print(f"  Top-3: {', '.join(f'{t} ({s})' for t, s in top3)}")

    total_results += 1

print(f"\n{'=' * 60}")
print("ПІДСУМКОВИЙ АНАЛІЗ:")
print(f"  Запитів протестовано: {total_results}")
print(f"  Запитів, де шум потрапив у Top-10: {noise_appeared_count}")
print(f"  Відсоток 'забруднених' результатів: {noise_appeared_count / total_results * 100:.1f}%")

print("""
ВИСНОВКИ:
1. Семантичний пошук ізолює шум добре для тематично відмінних запитів.
   Рецепти та технічні інструкції зазвичай НЕ потрапляють при запитах
   про фільми/серіали — косинусна відстань між цими доменами велика.

2. При запитах, тематично близьких до шуму (кулінарія, техніка),
   сміттєві тексти МОЖУТЬ потрапити у результати.

3. Рекомендовані методи фільтрації семантичного шуму:
   - Metadata filtering: фільтрувати по полю 'type' != 'NOISE'
   - Порогове значення схожості: відхиляти результати з similarity < 0.3
   - Pre-processing: валідація документів перед індексацією
   - Domain-specific моделі: навчені на конкретній предметній області
""")
