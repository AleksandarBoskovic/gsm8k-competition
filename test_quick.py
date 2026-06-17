"""Quick test: 2 questions to verify accuracy on CPU."""
import json, time
from to_import.agent import Agent

with open("question_set.json") as f:
    items = json.load(f)

easy = [it for it in items if it.get("difficulty") != "hard"][:1]
hard = [it for it in items if it.get("difficulty") == "hard"][:1]
test_items = easy + hard

questions = [it["question"] for it in test_items]
gold = [float(it["answer"].rsplit("####", 1)[-1].strip().replace(",", "")) for it in test_items]

print("Gold:", gold)
a = Agent()
t0 = time.time()
floats, traces = a.answer(questions)
elapsed = time.time() - t0
print(f"Time: {elapsed:.1f}s")
print(f"Pred: {floats}")
correct = sum(1 for p, g in zip(floats, gold) if abs(p - g) < 1e-6)
print(f"Score: {correct}/{len(gold)}")
for i in range(len(questions)):
    mark = "OK" if abs(floats[i] - gold[i]) < 1e-6 else "WRONG"
    print(f"  Q{i}: pred={floats[i]} gold={gold[i]} [{mark}]")
    print(f"  Trace tail: ...{traces[i][-150:]}")
