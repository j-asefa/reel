"""Probe and reference prompts for the real nanochat run (shared by crhook.py and checks.py)."""
import random

FACTS = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"),
         ("The capital of Italy is", " Rome"), ("The capital of Germany is", " Berlin"),
         ("The capital of Spain is", " Madrid"), ("The opposite of hot is", " cold"),
         ("The color of the sky is", " blue"), ("One, two, three, four,", " five"),
         ("Monday, Tuesday,", " Wednesday"), ("The largest planet in the solar system is", " Jupiter"),
         ("The chemical symbol for gold is", " Au"), ("The opposite of up is", " down")]


def build_probes(tokenizer):
    """24 prompts: 8 short induction, 8 long induction (answer > 512 tokens back), 8 facts."""
    bos, V = tokenizer.get_bos_token_id(), tokenizer.get_vocab_size()
    rng = random.Random(1234)
    prompts, targets, labels = [], [], []
    for kind, n in (("short", 24), ("long", 600)):
        for i in range(8):
            seq = [rng.randrange(1000, V - 1000) for _ in range(n)]   # away from bytes and specials
            prompts.append([bos] + seq + seq[:12])
            targets.append(seq[12])
            labels.append(f"induction-{kind}-{i} (repeat after {n} random tokens)")
    for text, ans in FACTS:
        a = tokenizer.encode(ans)
        if len(a) == 1 and len(labels) < 24:
            prompts.append([bos] + tokenizer.encode(text))
            targets.append(a[0])
            labels.append(f"{text} →{ans}")
    return prompts, targets, labels


def reference_prompts(tokenizer, n=32, length=256):
    from nanochat.dataset import parquets_iter_batched
    bos, out = tokenizer.get_bos_token_id(), []
    for texts in parquets_iter_batched(split="val"):
        for t in texts:
            ids = [bos] + tokenizer.encode(t)
            if len(ids) >= length:
                out.append(ids[:length])
            if len(out) == n:
                return out
    return out
