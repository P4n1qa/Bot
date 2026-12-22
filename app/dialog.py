"""Діалоговий менеджер: визначає намір, веде контекст і формує відповідь."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .config import Settings
from .data import Catalog
from .nlp import entities
from .nlp.hybrid import UNKNOWN, Prediction, decide
from .nlp.text import content_lemmas, lemmatize, tokenize
from .retrieval import KnowledgeIndex
from .storage import Storage

INTENT_TITLES = {
    "schedule": "Розклад",
    "news": "Новини",
    "contacts": "Контакти",
    "documents": "Документи",
    "consultation": "Консультації",
    "session": "Сесія та канікули",
    "admission": "Вступ",
    "greeting": "Привітання",
    "thanks": "Завершення розмови",
    "help": "Допомога",
}
MENU = ("schedule", "news", "contacts", "documents", "consultation", "session", "admission")
KNOWLEDGE_INTENTS = {"documents", "session", "admission"}
FALLBACK_LINKS = {
    "documents": "https://docs.ztu.edu.ua/",
    "session": "https://ztu.edu.ua/page/541.html",
    "admission": "https://docs.ztu.edu.ua/?mdocs-file=501",
}
CANCEL_WORDS = {"скасувати", "відміна", "відмінити", "стоп"}
FOLLOW_UP_FILLERS = {"а", "і", "й", "та", "у", "в", "на", "до", "для", "щодо", "про", "ще", "як", "група"}
GENERIC_NEWS_LEMMAS = {"новина", "кафедра", "факультет", "університет", "подія", "студент"}

Buttons = list[tuple[str, str]]


@dataclass
class Reply:
    text: str
    buttons: Buttons = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    intent: str = ""
    confidence: float = 1.0
    status: str = "accepted"
    booking_id: int | None = None


def day_title(day: date) -> str:
    return f"{entities.WEEKDAYS[day.weekday()].capitalize()}, {day:%d.%m.%Y}"


class DialogManager:
    def __init__(
        self,
        catalog: Catalog,
        classifier,
        storage: Storage,
        settings: Settings,
        clock: Callable[[], datetime] = datetime.now,
        use_context: bool = True,
    ) -> None:
        self.catalog = catalog
        self.classifier = classifier
        self.storage = storage
        self.settings = settings
        self.clock = clock
        self.use_context = use_context
        self.index = KnowledgeIndex(catalog.knowledge)

    # ------------------------------------------------------------------ вхідні точки
    def handle_text(self, user_key: str, text: str, name: str = "") -> Reply:
        started = time.perf_counter()
        text = text.strip()[:1000]
        state = self.storage.load_state(user_key)
        reply = self._route_text(user_key, state, text, name)
        self.storage.save_state(user_key, state)
        elapsed = (time.perf_counter() - started) * 1000
        self.storage.log(user_key, text, reply.intent, reply.confidence, reply.status, reply.sources, elapsed)
        return reply

    def handle_action(self, user_key: str, payload: str, name: str = "") -> Reply:
        """Обробляє натискання кнопки. Payload має вигляд «дія:аргументи»."""
        state = self.storage.load_state(user_key)
        action, _, argument = payload.partition(":")
        handler = getattr(self, f"_action_{action}", None)
        try:
            reply = handler(user_key, state, argument, name) if handler else None
        except (KeyError, ValueError, StopIteration):
            reply = None
        if reply is None:
            reply = Reply("Ця кнопка вже не діє. Поставте запитання ще раз.", intent="expired")
        self.storage.save_state(user_key, state)
        return reply

    # ------------------------------------------------------------------ маршрутизація
    def _route_text(self, user_key: str, state: dict, text: str, name: str) -> Reply:
        if flow_reply := self._continue_flow(user_key, state, text, name):
            return flow_reply

        prediction = self.classify(text)
        intent = self._resolve_intent(state, text, prediction)
        if intent == UNKNOWN:
            reply = self._unknown()
        elif prediction.status == "ambiguous" and intent == prediction.intent:
            state["pending_text"] = text
            options = [prediction.intent, prediction.second]
            reply = Reply(
                "Уточніть, будь ласка, що вас цікавить:",
                [(INTENT_TITLES[i], f"intent:{i}") for i in options],
                [f"clarify:{i}" for i in options],
            )
        else:
            reply = self._answer(user_key, state, intent, text)
        reply.intent, reply.confidence = intent, prediction.confidence
        reply.status = "accepted" if intent != UNKNOWN and prediction.status == "rejected" else prediction.status
        return reply

    def classify(self, text: str) -> Prediction:
        return decide(self.classifier.scores(text), self.settings.threshold, self.settings.margin)

    def _resolve_intent(self, state: dict, text: str, prediction: Prediction) -> str:
        """Уточнює намір за контекстом розмови та сутностями в репліці."""
        today = self.clock().date()
        teachers = entities.extract_teachers(text, self.catalog.teachers)
        day = entities.extract_day(text, today)
        group = entities.extract_group(text, self.catalog.groups)
        last = state.get("last_intent") if self.use_context else None

        if self._is_follow_up(text, bool(teachers), bool(day or group)):
            if teachers:
                return last if last in {"contacts", "consultation"} else "contacts"
            return "schedule"
        if prediction.status == "rejected" and teachers:
            return last if last in {"contacts", "consultation"} else "contacts"
        return prediction.intent

    @staticmethod
    def _is_follow_up(text: str, has_teacher: bool, has_day_or_group: bool) -> bool:
        """Коротка репліка, що складається лише із сутності та службових слів («а в п'ятницю?»)."""
        if not (has_teacher or has_day_or_group):
            return False
        rest = [t for t in tokenize(text) if t not in FOLLOW_UP_FILLERS]
        limit = 3 if has_teacher or any(t.isdigit() for t in rest) else 1
        return len(rest) <= limit and not set(lemmatize(text)) & _TOPIC_LEMMAS

    def _answer(self, user_key: str, state: dict, intent: str, text: str) -> Reply:
        state["last_intent"] = intent
        if intent in KNOWLEDGE_INTENTS:
            return self._knowledge(intent, text)
        return {
            "schedule": lambda: self._schedule(state, text),
            "news": lambda: self._news(text),
            "contacts": lambda: self._contacts(text),
            "consultation": lambda: self._consultation(user_key, state, text),
            "greeting": lambda: Reply(
                "Вітаю! Я бот кафедри комп'ютерних наук. Запитайте про розклад, новини, контакти, "
                "документи чи консультації.", self._menu(), ["greeting"]),
            "thanks": lambda: Reply("Радий допомогти! Звертайтеся ще.", sources=["thanks"]),
            "help": self._help,
        }[intent]()

    # ------------------------------------------------------------------ відповіді
    @staticmethod
    def _menu() -> Buttons:
        return [(INTENT_TITLES[i], f"intent:{i}") for i in MENU]

    def _help(self) -> Reply:
        return Reply(
            "Пишіть звичайними словами, наприклад:\n"
            "• «Які пари завтра?»\n"
            "• «Пошта Сугоняк»\n"
            "• «Запиши мене на консультацію до Левківського»\n"
            "• «Вимоги до курсової»\n"
            "• «Коли зимова сесія?»\n\n"
            "Команди: /start, /help, /group — змінити групу, /my — мої записи, /cancel — скасувати дію.",
            self._menu(),
            ["help"],
        )

    def _unknown(self) -> Reply:
        return Reply(
            "Не впевнений, що правильно зрозумів. Я відповідаю лише на питання про кафедру та навчання. "
            "Переформулюйте запит або оберіть тему:",
            self._menu(),
        )

    def _schedule(self, state: dict, text: str) -> Reply:
        plan = self.catalog.schedule
        words = set(lemmatize(text))
        today = self.clock().date()
        day = entities.extract_day(text, today)
        group = entities.extract_group(text, self.catalog.groups)
        if group is None and day is None and (words & {"дзвінок", "тривати"} or "котрий" in words):
            lines = [f"{n} пара: {t}" for n, t in plan["pairs"].items()]
            return Reply(
                "Час пар (пара триває 80 хвилин без перерви):\n" + "\n".join(lines) + f"\n\n{plan['note']}",
                sources=["schedule:pairs"],
            )
        if group is not None:
            if group not in self.catalog.groups:
                return Reply(
                    f"Не маю розкладу групи {group}. Перевірте його на https://rozklad.ztu.edu.ua або оберіть групу:",
                    self._group_buttons(), ["schedule:unknown_group"],
                )
            state["group"] = group
        if "group" not in state:
            state["pending_text"] = text
            return Reply("Для якої групи показати розклад?", self._group_buttons(), ["schedule:ask_group"])
        if entities.extract_week(text):
            monday = today - timedelta(days=today.weekday())
            days = [self._day_plan(state["group"], monday + timedelta(days=i)) for i in range(5)]
            return Reply(
                f"Розклад групи {state['group']} на тиждень\n\n" + "\n\n".join(days) + f"\n\n{plan['note']}",
                sources=["schedule:week"],
            )
        day = day or today
        body = self._day_plan(state["group"], day)
        return Reply(
            f"Група {state['group']}\n{body}\n\n{plan['note']}",
            [("Наступний день", f"day:{(day + timedelta(days=1)).isoformat()}"), ("Увесь тиждень", "week:")],
            [f"schedule:{day.isoformat()}"],
        )

    def _group_buttons(self) -> Buttons:
        return [(g, f"group:{g}") for g in self.catalog.groups]

    def _day_plan(self, group: str, day: date) -> str:
        plan = self.catalog.schedule
        weeks = (day - date.fromisoformat(plan["week_one_monday"])).days // 7
        parity = "odd" if weeks % 2 == 0 else "even"
        lessons = [
            l for l in plan["groups"][group] if l["day"] == day.weekday() and l["week"] in ("all", parity)
        ]
        in_term = any(start <= day.isoformat() <= end for start, end in plan["teaching_periods"])
        title = day_title(day)
        if not in_term:
            title += "\nЗа графіком освітнього процесу це не навчальний день семестру. Типовий розклад на цей день тижня:"
        if not lessons:
            return f"{title}\nПар немає."
        lines = [
            f"{l['pair']}. {plan['pairs'][str(l['pair'])]} — {l['subject']} ({l['kind']}), ауд. {l['room']}"
            for l in sorted(lessons, key=lambda l: l["pair"])
        ]
        return "\n".join([title, *lines])

    def _news(self, text: str) -> Reply:
        items = self.storage.news()
        if not items:
            return Reply("Новин поки немає. Перегляньте https://fikt-news.ztu.edu.ua/", sources=["news:empty"])
        words = lemmatize(text)
        topic = set(words[words.index("про") + 1:]) - GENERIC_NEWS_LEMMAS if "про" in words else set()
        topic = {w for w in topic if len(w) > 3}
        header = "Останні новини факультету:"
        if topic:
            matched = [n for n in items if topic & set(content_lemmas(f"{n['title']} {n['summary']}"))]
            if matched:
                items, header = matched, "Новини за вашою темою:"
            else:
                header = "За цією темою новин не знайшов. Останні новини факультету:"
        lines = [f"• {date.fromisoformat(n['published']):%d.%m.%Y} — {n['title']}\n{n['link']}" for n in items[:5]]
        return Reply(header + "\n\n" + "\n\n".join(lines), sources=["news"])

    def _contacts(self, text: str) -> Reply:
        department = self.catalog.department
        words = set(lemmatize(text))
        teachers = entities.extract_teachers(text, self.catalog.teachers)
        if len(teachers) > 1:
            return self._choose_teacher(teachers, "contacts")
        if teachers:
            return self._teacher_card(teachers[0])
        if words & {"завідувач", "завідувати", "завідувачка"}:
            return self._teacher_card(self.catalog.teacher("65"))
        if any(w.startswith("декан") for w in words):
            office = department["dean_office"]
            return Reply(
                f"Деканат: {department['faculty']}\nДекан: {office['dean']}\nКабінет: {office['room']}\n"
                f"Телефон: {office['phone']}\nПошта: {office['email']}\n{office['url']}",
                sources=["dean"],
            )
        if words & {"список", "викладати", "працювати"}:
            lines = [f"• {t['name']} — {t['position']}" for t in self.catalog.teachers]
            return Reply("Викладачі кафедри:\n" + "\n".join(lines), sources=["teachers"])
        return Reply(
            f"{department['name']}\n{department['faculty']}\nАдреса: {department['address']}\n"
            f"Пошта: {department['email']}\n{department['url']}\n\nНапишіть прізвище викладача, щоб отримати його контакти.",
            sources=["dept"],
        )

    def _teacher_card(self, teacher: dict) -> Reply:
        lines = [teacher["name"], teacher["position"].capitalize()]
        if teacher["email"]:
            lines += [f"Пошта: {teacher['email']}", f"Кабінет: {teacher['room']}"]
        else:
            lines.append(f"Особистої пошти в базі немає, пишіть на кафедру: {self.catalog.department['email']}")
        lines.append(teacher["url"])
        buttons = []
        if teacher["id"] in self.catalog.consultations["slots"]:
            buttons = [("Записатися на консультацію", f"consult:{teacher['id']}")]
        return Reply("\n".join(lines), buttons, [f"teacher:{teacher['id']}"])

    @staticmethod
    def _choose_teacher(teachers: list[dict], purpose: str) -> Reply:
        action = "contact" if purpose == "contacts" else "consult"
        return Reply(
            "Кого саме ви маєте на увазі?",
            [(t["name"], f"{action}:{t['id']}") for t in teachers],
            [f"choose:{t['id']}" for t in teachers],
        )

    def _knowledge(self, category: str, text: str) -> Reply:
        found = self.index.search(text, k=3, category=category)
        if not found:
            return Reply(
                f"Не знайшов відповіді в базі знань. Перевірте офіційне джерело: {FALLBACK_LINKS[category]} "
                f"або напишіть на {self.catalog.department['email']}.",
                sources=[f"{category}:none"],
            )
        return self._article(found[0], found[1:])

    @staticmethod
    def _article(article: dict, related: list[dict] = ()) -> Reply:
        link = f"\n\nДжерело: {article['url']}" if article["url"] else ""
        return Reply(
            f"{article['title']}\n\n{article['text']}{link}",
            [(a["title"], f"article:{a['id']}") for a in related],
            [article["id"]],
        )

    # ------------------------------------------------------------------ консультації
    def _consultation(self, user_key: str, state: dict, text: str) -> Reply:
        words = set(lemmatize(text))
        if words & CANCEL_WORDS or "перенести" in words or ("мій" in words and "запис" in words):
            return self.my_bookings(user_key)
        teachers = entities.extract_teachers(text, self.catalog.teachers)
        if len(teachers) > 1:
            return self._choose_teacher(teachers, "consultation")
        if teachers:
            return self._offer_slots(state, teachers[0])
        state["flow"] = {"step": "teacher"}
        available = [t for t in self.catalog.teachers if t["id"] in self.catalog.consultations["slots"]]
        return Reply(
            "До якого викладача записати? Оберіть зі списку або напишіть прізвище.",
            [(self._short_name(t), f"consult:{t['id']}") for t in available],
            ["consultation"],
        )

    @staticmethod
    def _short_name(teacher: dict) -> str:
        surname, *given = teacher["name"].split()
        return f"{surname} {' '.join(g[0] + '.' for g in given)}"

    def free_slots(self, teacher_id: str, count: int = 3) -> list[tuple[str, str]]:
        """Найближчі прийомні години викладача протягом чотирьох тижнів, крім канікул."""
        now = self.clock()
        first_day, last_day = self.catalog.schedule["holidays"]
        result = []
        for offset in range(29):
            day = now.date() + timedelta(days=offset)
            if first_day <= day.isoformat() <= last_day:
                continue
            for slot in self.catalog.consultations["slots"].get(teacher_id, []):
                if slot["day"] == day.weekday() and (offset > 0 or slot["time"] > f"{now:%H:%M}"):
                    result.append((day.isoformat(), slot["time"]))
        return result[:count]

    def _offer_slots(self, state: dict, teacher: dict) -> Reply:
        state["last_intent"] = "consultation"
        slots = self.free_slots(teacher["id"])
        if not slots:
            state.pop("flow", None)
            contact = teacher["email"] or self.catalog.department["email"]
            return Reply(
                f"{teacher['name']}: у базі немає прийомних годин. Домовтеся про час поштою: {contact}",
                sources=[f"consultation:{teacher['id']}"],
            )
        state["flow"] = {"step": "slot", "teacher": teacher["id"]}
        return Reply(
            f"{teacher['name']} (каб. {teacher['room']}). Оберіть час консультації.\n{self.catalog.consultations['note']}",
            [(f"{date.fromisoformat(d):%d.%m} {entities.WEEKDAYS[date.fromisoformat(d).weekday()]}, {t}",
              f"slot:{teacher['id']}:{d}:{t}") for d, t in slots],
            [f"consultation:{teacher['id']}"],
        )

    def _continue_flow(self, user_key: str, state: dict, text: str, name: str) -> Reply | None:
        flow = state.get("flow")
        if not flow or not self.use_context:
            return None
        words = set(lemmatize(text))
        if words & CANCEL_WORDS and len(words) <= 3:
            return self.cancel_flow(user_key, state)
        if flow["step"] == "topic":
            flow.update(step="confirm", topic=text[:200])
            teacher = self.catalog.teacher(flow["teacher"])
            return Reply(
                f"Перевірте запис:\n{teacher['name']}\n{day_title(date.fromisoformat(flow['date']))}, {flow['time']}\n"
                f"Тема: {flow['topic']}\n\nПідтвердити?",
                [("Підтвердити", "confirm:yes"), ("Скасувати", "confirm:no")],
                ["consultation:confirm"], "consultation",
            )
        if flow["step"] == "confirm" and words & {"так", "підтвердити", "підтверджувати", "ок"}:
            return self._action_confirm(user_key, state, "yes", name)
        if flow["step"] == "confirm" and words & {"ні", "не"}:
            return self._action_confirm(user_key, state, "no", name)
        if flow["step"] == "slot":
            day = entities.extract_day(text, self.clock().date())
            match = [s for s in self.free_slots(flow["teacher"]) if (day and s[0] == day.isoformat()) or s[1] in text]
            if match:
                return self._action_slot(user_key, state, f"{flow['teacher']}:{match[0][0]}:{match[0][1]}", name)
        if flow["step"] in {"teacher", "slot"}:
            teachers = entities.extract_teachers(text, self.catalog.teachers)
            if len(teachers) == 1:
                reply = self._offer_slots(state, teachers[0])
                reply.intent = "consultation"
                return reply
            if teachers:
                reply = self._choose_teacher(teachers, "consultation")
                reply.intent = "consultation"
                return reply
        state.pop("flow")  # користувач змінив тему: обробляємо репліку як новий запит
        return None

    def cancel_flow(self, user_key: str, state: dict | None = None) -> Reply:
        own = state is None
        state = self.storage.load_state(user_key) if own else state
        had_flow = state.pop("flow", None)
        if own:
            self.storage.save_state(user_key, state)
        text = "Дію скасовано." if had_flow else "Немає активної дії."
        return Reply(text, self._menu(), ["cancel"], "consultation")

    def my_bookings(self, user_key: str) -> Reply:
        rows = self.storage.bookings(user_key)
        if not rows:
            return Reply("Активних записів немає.", sources=["consultation:my"], intent="consultation")
        lines = [
            f"№{r['id']}: {self.catalog.teacher(r['teacher_id'])['name']}, "
            f"{date.fromisoformat(r['slot_date']):%d.%m.%Y} о {r['slot_time']}. Тема: {r['topic']}"
            for r in rows
        ]
        return Reply(
            "Ваші записи:\n" + "\n".join(lines),
            [(f"Скасувати №{r['id']}", f"unbook:{r['id']}") for r in rows],
            ["consultation:my"], "consultation",
        )

    def ask_group(self) -> Reply:
        return Reply("Оберіть групу:", self._group_buttons(), ["schedule:ask_group"], "schedule")

    # ------------------------------------------------------------------ кнопки
    def _action_intent(self, user_key: str, state: dict, intent: str, name: str) -> Reply:
        if intent not in INTENT_TITLES:
            raise KeyError(intent)
        state.pop("flow", None)
        text = state.pop("pending_text", "")
        if not text and intent in KNOWLEDGE_INTENTS:
            state["last_intent"] = intent
            articles = [a for a in self.catalog.knowledge if a["category"] == intent]
            return Reply("Оберіть питання або напишіть своє:", [(a["title"], f"article:{a['id']}") for a in articles],
                         [intent], intent)
        reply = self._answer(user_key, state, intent, text)
        reply.intent = intent
        return reply

    def _action_group(self, user_key: str, state: dict, group: str, name: str) -> Reply:
        if group not in self.catalog.groups:
            raise KeyError(group)
        state["group"] = group
        state["last_intent"] = "schedule"
        reply = self._schedule(state, state.pop("pending_text", ""))
        reply.intent = "schedule"
        return reply

    def _action_day(self, user_key: str, state: dict, day: str, name: str) -> Reply:
        reply = self._schedule(state, f"{date.fromisoformat(day):%d.%m.%Y}")
        reply.intent = "schedule"
        return reply

    def _action_week(self, user_key: str, state: dict, argument: str, name: str) -> Reply:
        reply = self._schedule(state, "розклад на тиждень")
        reply.intent = "schedule"
        return reply

    def _action_article(self, user_key: str, state: dict, article_id: str, name: str) -> Reply:
        article = next(a for a in self.catalog.knowledge if a["id"] == article_id)
        reply = self._article(article)
        reply.intent = article["category"]
        return reply

    def _action_contact(self, user_key: str, state: dict, teacher_id: str, name: str) -> Reply:
        reply = self._teacher_card(self.catalog.teacher(teacher_id))
        reply.intent = "contacts"
        return reply

    def _action_consult(self, user_key: str, state: dict, teacher_id: str, name: str) -> Reply:
        reply = self._offer_slots(state, self.catalog.teacher(teacher_id))
        reply.intent = "consultation"
        return reply

    def _action_slot(self, user_key: str, state: dict, argument: str, name: str) -> Reply:
        teacher_id, day, slot_time = argument.split(":", 2)
        if (day, slot_time) not in self.free_slots(teacher_id):
            raise ValueError("слот недоступний")
        state["flow"] = {"step": "topic", "teacher": teacher_id, "date": day, "time": slot_time}
        return Reply("Коротко опишіть тему консультації.", [("Скасувати", "confirm:no")],
                     ["consultation:topic"], "consultation")

    def _action_confirm(self, user_key: str, state: dict, answer: str, name: str) -> Reply:
        if answer != "yes":
            return self.cancel_flow(user_key, state)
        flow = state.get("flow", {})
        if flow.get("step") != "confirm":
            raise ValueError("немає запису для підтвердження")
        del state["flow"]
        number = self.storage.add_booking(
            user_key, name, flow["teacher"], flow["date"], flow["time"], flow["topic"]
        )
        if number is None:
            return Reply("Ви вже записані на цей час. Переглянути записи: /my", sources=["consultation:duplicate"],
                         intent="consultation")
        teacher = self.catalog.teacher(flow["teacher"])
        return Reply(
            f"Запис №{number} збережено: {teacher['name']}, {date.fromisoformat(flow['date']):%d.%m.%Y} о {flow['time']}.",
            sources=["consultation:booked"], intent="consultation", booking_id=number,
        )

    def _action_unbook(self, user_key: str, state: dict, booking_id: str, name: str) -> Reply:
        done = self.storage.cancel_booking(user_key, int(booking_id))
        return Reply(f"Запис №{booking_id} скасовано." if done else "Такого активного запису немає.",
                     sources=["consultation:cancelled"], intent="consultation")


# Слова, які самі називають тему, тому репліка з ними не є продовженням попередньої.
_TOPIC_LEMMAS = {
    "розклад", "пара", "заняття", "лекція", "новина", "контакт", "пошта", "телефон", "кабінет", "документ",
    "консультація", "записати", "записатися", "запис", "сесія", "екзамен", "іспит", "канікули", "вступ", "погода",
}
