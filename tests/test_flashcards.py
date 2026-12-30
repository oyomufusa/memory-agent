import unittest
from datetime import datetime, timedelta, timezone

from agent.flashcards import generate_flashcards, review_card
from agent.fsrs import CardState, interval_days, retrievability, review
from agent.model import FakeModel
from agent.store import MemoryStore

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc)


class TestFSRS(unittest.TestCase):
    def test_new_card_intervals_grow_with_rating(self):
        dues = [review(CardState(), r, NOW)[1] for r in (1, 2, 3, 4)]
        self.assertLess(dues[0], dues[1])
        self.assertLess(dues[1], dues[2])
        self.assertLess(dues[2], dues[3])

    def test_retrievability_decays(self):
        self.assertAlmostEqual(retrievability(0, 10), 1.0)
        self.assertLess(retrievability(20, 10), retrievability(5, 10))
        # 间隔=稳定性时保持率约 0.9
        self.assertAlmostEqual(retrievability(10, 10), 0.9, places=2)

    def test_success_grows_stability_lapse_shrinks(self):
        state, _ = review(CardState(), 3, NOW)
        later = NOW + timedelta(days=interval_days(state.stability))
        good, _ = review(state, 3, later)
        self.assertGreater(good.stability, state.stability)
        forgot, due = review(state, 1, later)
        self.assertLess(forgot.stability, state.stability)
        self.assertEqual(forgot.lapses, 1)
        self.assertLess(due, later + timedelta(days=1))


class TestFlashcards(unittest.TestCase):
    def test_generate_and_review(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("进程控制块 PCB 记录进程状态", layer="knowledge",
                        source="doc:os.md", key="doc.os.001")
        model = FakeModel([
            {"content": '[{"question": "PCB 记录什么？", "answer": "进程状态"}]',
             "tool_calls": []}])
        report = generate_flashcards(model, store)
        self.assertEqual(report["created"], 1)
        due = store.due_flashcards()
        self.assertEqual(len(due), 1)
        result = review_card(store, due[0]["id"], 3)
        self.assertEqual(result["reps"], 1)
        self.assertEqual(store.flashcard_stats()["due"], 0)


if __name__ == "__main__":
    unittest.main()
