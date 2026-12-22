# Telegram-бот кафедри комп'ютерних наук

Бот відповідає українською на запити про розклад, новини, контакти, документи, консультації, сесію та вступ.
Намір визначає гібридний класифікатор (символьні n-грами TF-IDF, логістична регресія та правила),
а довідкові відповіді знаходить гібридний пошук BM25 + TF-IDF.

## Запуск у Windows

1. Встановіть Python 3.13 з https://www.python.org/downloads/.
2. Без Telegram: двічі клацніть `run_console.bat`.
3. У Telegram: створіть бота в @BotFather, скопіюйте `.env.example` у `.env`, впишіть `BOT_TOKEN`
   і двічі клацніть `run_bot.bat`.

## Запуск вручну

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python -m app.cli                   # консоль
.venv/bin/python -m app.telegram_bot          # Telegram, потрібен .env
```

Docker: `docker build -t department-bot . && docker run --env-file .env -v bot-state:/state department-bot`

## Структура

| Шлях | Призначення |
|---|---|
| `app/dialog.py` | діалоговий менеджер, сценарій запису на консультацію |
| `app/nlp/` | нормалізація, правила, моделі, гібрид, сутності |
| `app/retrieval.py` | пошук у базі знань |
| `app/storage.py`, `app/news.py` | SQLite та RSS новин |
| `app/telegram_bot.py`, `app/cli.py` | адаптери Telegram і консолі |
| `data/` | довідники, база знань, навчальні й тестові набори |
| `experiments/` | добір моделі, оцінювання, результати |
| `tests/` | автоматичні тести |

## Дані

Контакти, документи, дати сесії та новини взято з відкритих сторінок ztu.edu.ua у грудні 2026 року.
Розклад занять і графік консультацій **демонстраційні**: замініть `data/schedule.json` і `data/consultations.json`
дійсними. Навчальні й тестові запити складено штучно, це не журнал реальних користувачів.

Бот зберігає в `bot.sqlite3` тексти запитів (з хешем користувача) та записи на консультації з іменем.

## Тести й експерименти

```
pip install -r requirements-dev.txt
python -m pytest
python -m experiments.select_model     # добір параметрів, без тестового набору
python -m experiments.evaluate         # підсумкове оцінювання
python -m experiments.learning_curve
```
