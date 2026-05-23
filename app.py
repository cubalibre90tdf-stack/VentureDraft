from pathlib import Path
from datetime import datetime
import requests
import shutil
import os
from groq import Groq
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

BASE = Path(__file__).parent
NOTES_DIR = BASE / "notes"
DONE_DIR  = BASE / "done"
PRD_DIR   = BASE / "prd"
def search_google(query, num=5):
    print(f"    Ищу в Google: {query}")
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": num, "gl": "ru", "hl": "ru"},
            timeout=10
        )
        data = resp.json()
        results = []
        for item in data.get("organic", []):
            results.append(f"- {item.get('title','')}: {item.get('snippet','')} ({item.get('link','')})")
        return "\n".join(results) if results else "Результатов нет"
    except Exception as e:
        return f"Ошибка поиска: {e}"

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def make_slug(notes_text, client):
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": (
            "Read these notes and give a SHORT name for this business idea in Russian. "
            "Maximum 2-3 words, lowercase, use hyphens instead of spaces, no special characters. "
            "Examples: voditel-yaroslavl, meditsinskaya-klinika, detskaya-odezhda. "
            "Output ONLY the slug, nothing else.\n\nNotes:\n" + notes_text
        )}],
        temperature=0.3,
        max_tokens=20,
    )
    raw = resp.choices[0].message.content.strip().lower()
    safe = "".join(c for c in raw if c.isalnum() or c == "-")
    return safe[:40] or "biznes"

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def extract_queries(notes_text, client):
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": (
            "Read these notes and write EXACTLY 3 short search queries for Google. "
            "Use specific city/region names from notes. "
            "Focus on: companies with phone numbers, market prices, competitors. "
            "Output only 3 queries, one per line, no numbering, no extra text.\n\nNotes:\n"
            + notes_text
        )}],
        temperature=0.3,
    )
    lines = resp.choices[0].message.content.strip().split("\n")
    return [q.strip() for q in lines if q.strip()][:3]

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def generate_prd(notes_text, search_data, client):
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "Ты — опытный бизнес-аналитик и продакт-менеджер. Пиши ТОЛЬКО на русском языке."
            },
            {
                "role": "user",
                "content": (
                    "Напиши детальный PRD и бизнес-план строго на русском языке.\n\n"
                    "ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:\n"
                    "1. Используй конкретные данные из заметок и данных Google-поиска\n"
                    "2. В разделе логистики укажи реальные названия компаний, телефоны, адреса из поиска\n"
                    "3. Пиши конкретные цифры: затраты в рублях, сроки, KPI\n"
                    "4. Никаких общих фраз — только конкретика\n"
                    "5. Каждый раздел минимум 150 слов\n\n"
                    "СТРУКТУРА ДОКУМЕНТА:\n"
                    "# 1. Описание продукта\n"
                    "# 2. Проблема и решение\n"
                    "# 3. Целевая аудитория\n"
                    "# 4. Основные функции\n"
                    "# 5. Бизнес-модель и монетизация\n"
                    "# 6. Финансовый план (таблица расходов в рублях)\n"
                    "# 7. Логистика и партнёры (конкретные контакты из Google-поиска)\n"
                    "# 8. Маркетинг и продвижение\n"
                    "# 9. Риски и как их снизить\n"
                    "# 10. Следующие шаги с дедлайнами\n\n"
                    "ЗАМЕТКИ ПОЛЬЗОВАТЕЛЯ:\n"
                    + notes_text
                    + "\n\nДАННЫЕ ИЗ GOOGLE (использовать обязательно):\n"
                    + search_data
                )
            }
        ],
        temperature=0.7,
        max_tokens=8000,
    )
    return resp.choices[0].message.content

def chat_mode(client):
    prds = sorted(PRD_DIR.glob("*.md"), reverse=True)
    if not prds:
        print("Папка prd/ пуста. Сначала создай хотя бы один PRD.")
        return

    print("\nГотовые PRD-документы:")
    for i, f in enumerate(prds, 1):
        print(f"  {i} — {f.name}")

    choice = input("\nВведи номер нужного PRD: ").strip()
    try:
        selected = prds[int(choice) - 1]
    except (ValueError, IndexError):
        print("Неверный выбор.")
        return

    prd_text = selected.read_text(encoding="utf-8")
    print(f"\nЗагружен: {selected.name}")
    print("\n" + "="*50)
    print("РЕЖИМ ВОПРОСОВ. Напиши 'выход' чтобы завершить.")
    print("="*50)

    history = [
        {
            "role": "system",
            "content": (
                "Ты — бизнес-консультант. Отвечай на вопросы по PRD-документу "
                "развёрнуто и конкретно. Пиши только на русском языке.\n\n"
                "ДОКУМЕНТ PRD:\n" + prd_text
            )
        }
    ]

    while True:
        question = input("\nТвой вопрос: ").strip()
        if not question or question.lower() in ["выход", "exit", "quit"]:
            print("Выходим.")
            break
        history.append({"role": "user", "content": question})
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=history,
            temperature=0.7,
            max_tokens=2000,
        )
        answer = resp.choices[0].message.content
        history.append({"role": "assistant", "content": answer})
        print(f"\nОтвет:\n{answer}\n")

def process_all_notes(client):
    note_files = list(NOTES_DIR.glob("*.txt"))

    if not note_files:
        print("Папка notes/ пуста. Добавь .txt файлы с заметками.")
        return

    print(f"\nНайдено заметок: {len(note_files)}")
    print("-" * 40)

    for note_file in note_files:
        print(f"\n📄 Обрабатываю: {note_file.name}")
        notes_text = note_file.read_text(encoding="utf-8")

        print("  Придумываю название...")
        slug = make_slug(notes_text, client)

        print("  Определяю поисковые запросы...")
        queries = extract_queries(notes_text, client)

        print("  Ищу данные в Google...")
        all_data = []
        for q in queries:
            result = search_google(q)
            all_data.append(f"\n=== {q} ===\n{result}")
        search_data = "\n".join(all_data)

        print("  Генерирую PRD...")
        prd = generate_prd(notes_text, search_data, client)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        out_name = f"prd_{timestamp}_{slug}.md"
        out_path = PRD_DIR / out_name
        out_path.write_text(prd, encoding="utf-8")

        shutil.move(str(note_file), str(DONE_DIR / note_file.name))

        print(f"  ✅ Готово! → prd/{out_name}")
        print(f"  📦 Заметка перемещена → done/{note_file.name}")

    print("\n" + "="*40)
    print(f"Все заметки обработаны! PRD сохранены в папку prd/")

def main():
    client = Groq(api_key=GROQ_API_KEY)

    print("\n" + "="*40)
    print("  PRD ГЕНЕРАТОР")
    print("="*40)
    print("\nЧто хочешь сделать?")
    print("1 — Обработать все заметки из папки notes/")
    print("2 — Задать вопрос по готовому PRD")
    choice = input("\nВведи 1 или 2: ").strip()

    if choice == "1":
        process_all_notes(client)
    elif choice == "2":
        chat_mode(client)
    else:
        print("Неверный выбор. Введи 1 или 2.")

if __name__ == "__main__":
    main()