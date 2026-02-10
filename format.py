import json

INPUT = "data/full_train_per_persona_random_5K.json"
OUTPUT = "data/full_train_random_5K_qwen.json"

SYSTEM_PROMPT = (
    "Provide the answer to the question directly and concisely, without introductions, "
    "impersonating the user, apologies, or conversational fillers and filters, "
    "respecting the provided User-Attributes of the user asking the question, "
    "while answering questions."
)


def persona_to_text(p):
    return "\n".join(
        f"{k}: {v}" for k, v in p.items()
        if str(v).strip()
    )


raw = json.load(open(INPUT))
out = []

for row in raw["data"]:
    persona = raw["personas"][row["persona_id"]]
    persona_block = persona_to_text(persona)

    system_text = SYSTEM_PROMPT + "\n\n" + persona_block
    question = row["question"].strip()
    chosen_ans = row["chosen"].strip()
    rejected_ans = row["rejected"].strip()

    chosen_messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": question},
        {"role": "assistant", "content": chosen_ans},
    ]

    rejected_messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": question},
        {"role": "assistant", "content": rejected_ans},
    ]

    out.append({
        "chosen": chosen_messages,
        "rejected": rejected_messages
    })


with open(OUTPUT, "w") as f:
    json.dump(out, f, indent=2)

print(f"✅ Saved {len(out)} samples → {OUTPUT}")
