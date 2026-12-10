"""Проверка работы с настоящей локальной моделью."""
from agent import Agent, load_notes, local_model

CASES = (
    ("Какие лекции доступны?", "list_lectures", "Основы машинного обучения", None),
    ("Как заметить переобучение по ошибке на валидационной выборке?", "search_notes", "раст", "ml#2"),
    ("Что сохраняет LEFT JOIN, если совпадений справа нет?", "search_notes", "все строки левой таблицы", "db#2"),
    ("Для чего в тексте нужны эмбеддинги?", "search_notes", "вектор", "nlp#1"),
    ("Сколько спутников у Юпитера?", "search_notes", None, None),
)

if __name__ == "__main__":
    agent = Agent(load_notes(), local_model)
    passed = 0
    for question, tool, expected, source in CASES:
        result = agent.ask(question)
        ok = result["tool"] == tool
        if expected is None:
            ok = ok and result["status"] == "no_answer" and not result["sources"]
        else:
            ok = ok and expected.casefold() in result["answer"].casefold()
            if source:
                ok = ok and source in result["sources"]
        passed += ok
        print(f'{"OK" if ok else "FAIL"} | {question}\n{result}', flush=True)
    print(f"Итого: {passed}/{len(CASES)}")
    raise SystemExit(passed != len(CASES))
