"""Is the held-out set held out: probe rows that are also training rows, exactly or nearly."""
import json

from circuitreel import overlap
from circuitreel.cli import main

TRAIN = [{"prompt": f"Ticket: my order number {i} arrived damaged and I would like a replacement sent\nQueue:", "answer": " returns"}
         for i in range(200)]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_exact_copies_are_found_whatever_their_case_and_spacing():
    held = [{"prompt": "TICKET: my order   number 7 arrived damaged and I would like a replacement sent\n\nQueue:", "target": " returns"},
            {"prompt": "Ticket: the app logs me out every time I open the settings page\nQueue:", "target": " bugs"}]
    out = overlap.compare(TRAIN, held)
    assert (out["held_out_rows"], out["training_rows"], out["exact"], out["near"]) == (2, 200, 1, 0)
    assert out["examples"][0]["similarity"] == 1.0 and "order number 7 " in out["examples"][0]["training"]


def test_near_copies_are_found_and_rows_that_only_share_a_template_are_not():
    near = {"prompt": "Ticket: my order number 12 arrived damaged and I would like a replacement sent please\nQueue:"}
    template_only = {"prompt": "Ticket: the invoice shows the wrong billing address for last month\nQueue:"}
    out = overlap.compare(TRAIN, [near, template_only])
    assert (out["exact"], out["near"]) == (0, 1) and 0.8 <= out["examples"][0]["similarity"] < 1.0
    # the string comparison people try first finds none of these
    assert near["prompt"] not in {r["prompt"] for r in TRAIN}
    # a stricter threshold lets it go
    assert overlap.compare(TRAIN, [near], near=0.95)["near"] == 0


def test_chat_rows_are_compared_by_what_the_model_is_given_and_not_by_the_answer():
    train = [{"messages": [{"role": "user", "content": "What is the refund window for opened items?"},
                           {"role": "assistant", "content": "Thirty days."}]}]
    same_question = [{"messages": [{"role": "user", "content": "what is the refund window for opened items?"},
                                   {"role": "assistant", "content": "A different answer entirely."}]}]
    same_answer = [{"messages": [{"role": "user", "content": "How long is the warranty on a kettle?"},
                                 {"role": "assistant", "content": "Thirty days."}]}]
    assert overlap.compare(train, same_question)["exact"] == 1
    assert overlap.compare(train, same_answer)["exact"] == 0
    assert overlap.given_text({"label": 3}) is None and overlap.compare([{"label": 3}], same_answer)["rows_without_text"] == 1


def test_the_finding_is_a_warning_from_one_row_in_twenty_and_a_note_below(tmp_path):
    held = [{"prompt": f"Ticket: something entirely unrelated to orders, case {i}\nQueue:"} for i in range(99)]
    one = overlap.finding(overlap.compare(TRAIN, held + [TRAIN[3]]))
    assert one["severity"] == "note" and one["id"] == "held_out_rows_in_training_data" and "1 of the 100 probe rows" in one["message"]
    many = overlap.finding(overlap.compare(TRAIN, held[:15] + TRAIN[:5]))
    assert many["severity"] == "warning" and many["evidence"]["exact"] == 5
    assert overlap.finding(overlap.compare(TRAIN, held)) is None


def test_the_command_exits_1_when_rows_are_shared(tmp_path, capsys):
    train = write(tmp_path / "train.jsonl", TRAIN)
    clean = write(tmp_path / "clean.jsonl", [{"prompt": "Ticket: the app crashes when I rotate my phone\nQueue:"}])
    leaked = write(tmp_path / "leaked.jsonl", [TRAIN[0], {"prompt": "Ticket: the app crashes when I rotate my phone\nQueue:"}])
    assert main(["overlap", train, clean]) == 0
    assert "none found. Paraphrases are not found" in capsys.readouterr().out
    assert main(["overlap", train, leaked]) == 1
    assert "1 of 2 held-out rows are also among the 200 training rows (1 exact, 0 near)" in capsys.readouterr().out
    assert main(["overlap", train, str(tmp_path / "missing.jsonl")]) == 2
