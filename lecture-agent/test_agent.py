import unittest
from unittest.mock import Mock

from agent import Agent, load_notes


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.notes = load_notes()

    def test_search_cites_retrieved_excerpt(self):
        model = Mock(side_effect=[
            '{"tool":"search_notes","query":"переобучение валидационной"}',
            '{"answer":"Растёт ошибка на валидационной выборке.","sources":["ml#2"]}',
        ])
        result = Agent(self.notes, model).ask("Как заметить переобучение?")
        self.assertEqual(result["tool"], "search_notes")
        self.assertEqual(result["sources"], ["ml#2"])
        self.assertIn("ml#2", model.call_args.args[1])

    def test_lists_lectures_without_generating_titles(self):
        model = Mock(return_value='{"tool":"list_lectures"}')
        result = Agent(self.notes, model).ask("Какие лекции доступны?")
        self.assertIn("Основы машинного обучения", result["answer"])
        self.assertEqual(model.call_count, 1)

    def test_unknown_topic_returns_no_answer(self):
        model = Mock(return_value='{"tool":"search_notes","query":"Юпитер телескоп"}')
        result = Agent(self.notes, model).ask("Сколько спутников у Юпитера?")
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(model.call_count, 1)

    def test_rejects_source_not_in_retrieved_context(self):
        model = Mock(side_effect=[
            '{"tool":"search_notes","query":"переобучение"}',
            '{"answer":"Ответ","sources":["missing#1"]}',
        ])
        self.assertEqual(Agent(self.notes, model).ask("Что такое переобучение?")["status"], "no_answer")


if __name__ == "__main__":
    unittest.main()
