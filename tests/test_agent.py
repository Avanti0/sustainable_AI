import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent import _background_context, _date_hints, _parse_chat, _parse_events, answer


QUESTION = {"since": "2026-11-25 00:00", "asked_on": "2026-11-25 20:00"}
RETURN_DAY = date(2026, 11, 25)


def row(course="OS", kind="exam", day="2026-12-05", source="M1"):
    return {"course": course, "kind": kind, "date": day, "source": source}


def reply(*rows):
    return json.dumps({"events": rows})


class ParseChatTests(unittest.TestCase):
    def test_retains_timetable_and_short_followup(self):
        messages = _parse_chat(
            "25/11/26, 10:00 am - Varun CR: Endsem timetable:\n"
            "DSA endsem - 2 Dec, SH1\n"
            "CN endsem - 7 Dec, SH1\n"
            "25/11/26, 10:05 am - Arjun left\n"
            "25/11/26, 10:15 am - Aviral: now 5th, same time\n"
            "25/11/26, 10:18 am - Meera: +1\n"
        )
        self.assertEqual([m.id for m in messages], [1, 3])
        self.assertEqual(messages[0].text, "Endsem timetable:\nDSA endsem - 2 Dec, SH1\nCN endsem - 7 Dec, SH1")
        self.assertEqual(messages[1].text, "now 5th, same time")

    def test_date_hints_use_message_date_and_leave_named_anchor_to_model(self):
        relative, named = _parse_chat(
            "15/11/26, 10:00 am - Sparsh: PROB assignment due parso\n"
            "19/11/26, 12:00 pm - Varun CR: DSA quiz is Wednesday after Utsav\n"
        )
        self.assertEqual(_date_hints(relative), "parso=2026-11-17")
        self.assertEqual(_date_hints(named), "")

    def test_context_keeps_named_anchor_outside_recent_messages(self):
        earlier = _parse_chat(
            "28/10/26, 6:20 pm - Varun CR: Utsav is from 20th to 22nd Nov\n"
            "29/10/26, 9:00 am - Varun CR: unrelated old announcement\n"
            + "18/11/26, 11:00 am - Meera: recent message\n" * 15
        )
        missed = _parse_chat("19/11/26, 12:00 pm - Varun CR: DSA quiz is Wednesday after Utsav\n")
        background = _background_context(earlier, missed)
        self.assertEqual(background[0], earlier[0])
        self.assertNotIn(earlier[1], background)


class ParseEventsTests(unittest.TestCase):
    def test_deduplicates_without_combining_different_dates(self):
        events = _parse_events(
            reply(row(), row(), row(day="2026-12-07"), row(day="2026-11-24"), row(day="2026-11-25")),
            {"M1"}, RETURN_DAY,
        )
        self.assertEqual([event["date"] for event in events], ["2026-12-05", "2026-12-07", "2026-11-25"])
        self.assertEqual(set(events[0]), {"course", "kind", "date"})

    def test_rejects_invalid_events(self):
        for invalid in (row(course="ZZ"), row(kind="party"), row(day="2026-02-30")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _parse_events(reply(invalid), {"M1"}, RETURN_DAY)

    def test_excludes_events_without_eligible_sources(self):
        events = _parse_events(reply(row(source="B1"), row(source="M2"), row(source=True)), {"M1"}, RETURN_DAY)
        self.assertEqual(events, [])


class AnswerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chat.txt"

    def test_keeps_older_context_and_excludes_messages_after_question(self):
        self.path.write_text(
            "28/10/26, 6:20 pm - Varun CR: Original timetable\n"
            "25/11/26, 12:00 am - Varun CR: OS exam moved to 5 Dec\n"
            "25/11/26, 8:00 pm - Meera: Confirmed\n"
            "25/11/26, 8:01 pm - Varun CR: OS exam cancelled\n",
            encoding="utf-8",
        )
        with patch("agent.chat", return_value=reply(row(source="M2"))) as model:
            self.assertEqual(answer(QUESTION, str(self.path)), [{"course": "OS", "kind": "exam", "date": "2026-12-05"}])
        model.assert_called_once()
        prompt = model.call_args.args[0][1]["content"]
        background, missed = prompt.split("MISSED (eligible sources):")
        self.assertIn("Original timetable", background)
        self.assertNotIn("Original timetable", missed)
        self.assertIn("OS exam moved to 5 Dec", missed)
        self.assertIn("Confirmed", missed)
        self.assertNotIn("cancelled", prompt)
        self.assertTrue(model.call_args.kwargs["json_mode"])

    def test_skips_model_if_no_missed_messages(self):
        self.path.write_text("28/10/26, 6:20 pm - Varun CR: Original timetable\n", encoding="utf-8")
        with patch("agent.chat") as model:
            self.assertEqual(answer(QUESTION, str(self.path)), [])
        model.assert_not_called()

    def test_retries_invalid_reply_once(self):
        self.path.write_text("25/11/26, 9:00 am - Varun CR: OS exam moved to 5 Dec\n", encoding="utf-8")
        with patch("agent.chat", side_effect=["bad JSON", reply(row())]) as model:
            self.assertEqual(answer(QUESTION, str(self.path))[0]["date"], "2026-12-05")
        self.assertEqual(model.call_count, 2)
        self.assertIn("Fix the output", model.call_args.args[0][-1]["content"])
        with patch("agent.chat", return_value="bad JSON") as model:
            with self.assertRaisesRegex(ValueError, "Model did not return valid events"):
                answer(QUESTION, str(self.path))
        self.assertEqual(model.call_count, 2)
