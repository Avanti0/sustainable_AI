# What did I miss?

SustAInd hackathon · 4 December 2026 · SERC, IIIT Hyderabad

A WhatsApp catch-up agent for students who missed a class group conversation. It detects Android and iPhone exports automatically and lists upcoming class events.

## Before and after

![Before and after benchmark. Estimated energy fell from 17,019 J to 539 J and event F1 rose from 0.680 to 0.894 for both export formats.](docs/benchmark.svg)

- **Workshop starter** · 0.680 event F1, 17,019 J, 438 model calls, 30 code smells.
- **Final, Android and iPhone** · 0.894 event F1, 539 J and 7 model calls per export.

The final Android run used **96.8% less estimated energy** than the starter. The starter figures come from the [workshop briefing](problem.pdf). Both final runs used the same seven questions and event answer key as the starter. The change-request key adds venue annotations.

Each final run matched **10 of 10 scored venues**. All 11 matched events without a venue returned `null`. Each run missed three events and returned two extra events, including a superseded exam date. The harness reports venue accuracy separately under `Other fields`.

The final submission has one checker finding for the removed `tests/` folder. The benchmark runs reported zero findings before that removal.

The harness estimates energy from call and token counts using its [DGX Spark cost model](harness/energy_model.json). These figures are estimates per run.

## What changed

- The starter called the model per message, then ran extraction and summarisation passes. The final agent filters and groups messages in Python and uses one structured extraction call per question in both final runs.
- One parser handles both export formats. It keeps multiline announcements and skips export notices and placeholders for deleted messages or media.
- The agent validates event fields and message references. It checks room names against the transcript and returns the spelling used there. Missing or unspecified rooms return `null`.

The venue and iPhone change request added 61 lines and removed 22 in `agent.py` relative to the pre-request optimisation commit `3d2cfa4`.

## Run the evaluations

Use Python 3.10 or newer from the campus network. The supplied configuration points the harness at the lab's Qwen3.5-4B server.

```bash
python run.py
python -m harness.smells
```

For the venue evaluation, put the workshop's supplied `chat_ios.txt` and `dev_questions_cr.json` in `data/`, or pass their existing paths to the runner.

```bash
python run.py --chat data/chat.txt --questions data/dev_questions_cr.json
python run.py --chat data/chat_ios.txt --questions data/dev_questions_cr.json
```

## Event output

`answer(question: dict, chat_path: str) -> list[dict]` lists events announced or updated between `since` and `asked_on` that are still upcoming on the return date. The extraction prompt applies confirmed changes to the date and room and excludes cancellations. In JSON, a missing venue appears as `null`.

```json
[
  {"course": "CN", "kind": "exam", "date": "2026-11-19", "venue": "H204"},
  {"course": "PROB", "kind": "assignment", "date": "2026-11-17", "venue": null}
]
```

Courses use the workshop codes `DSA`, `OS`, `CN`, `DBMS` and `PROB`. Event kinds are `quiz`, `exam`, `assignment`, `lab` and `viva`. Every model call goes through `harness.llm.chat`. The submission keeps the supplied runner and harness for scoring.
