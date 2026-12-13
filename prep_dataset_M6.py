import json
import random
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"
TARGET_COUNT = 250

# the model will generate the the Q & Answer about this Topic.
topics = [
    "STM32 GPIO MODER, OTYPER, OSPEEDR, PUPDR, IDR, ODR, BSRR",
    "RCC and AHB1ENR/APB1ENR/APB2ENR clock enabling in STM32F4",
    "Bitwise operations in C for embedded registers (set, clear, toggle, mask)",
    "Volatile keyword, memory-mapped I/O, and pointers in embedded C",
    "Pull-up, pull-down, floating inputs, push-pull vs open-drain",
    "Timers, PWM generation, prescaler, and auto-reload registers",
    "UART, SPI, and I2C basics in microcontrollers",
    "Interrupts, NVIC, and ISR best practices in Cortex-M",
]
# 3 Ways to write thr Q.
styles = [
    "Explain clearly for a beginner embedded engineer.",
    "Give a short technical Q&A answer.",
    "Mention one common pitfall and how to avoid it.",
]

# Ask Llama To generate Q & A
def fetch_examples(topic, style, n=20):
    # prepaare the message sent to the model.
    prompt = f"""Create {n} distinct Q&A examples about: {topic}.
Style: {style}
Return ONLY a JSON array of objects, each with "instruction" and "output" keys.
Keep each answer concise (1-3 sentences)."""

    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.7},
            },
            timeout=120,
        )
        res.raise_for_status()
        text = res.json().get("response", "")
    except Exception as err:
        print(f"Request error: {err}")
        return []

    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end <= 0:
        return []

    try:
        data = json.loads(text[start:end])
        return data if isinstance(data, list) else []
    except Exception:
        return []

# Collect the dataset 
def build_dataset():
    collected = []
    attempts = 0
    max_attempts = 30

    while len(collected) < TARGET_COUNT and attempts < max_attempts:
        attempts += 1
        topic = random.choice(topics)
        style = random.choice(styles)
        batch = fetch_examples(topic, style, n=20)

        for item in batch:
            if not isinstance(item, dict):
                continue
            inst = str(item.get("instruction", "")).strip() #collect the Q & instructions
            out = str(item.get("output", "")).strip() # Collect the Answer
            if inst and out:
                collected.append({"instruction": inst, "input": "", "output": out})

        print(f"Attempt {attempts}: collected {len(collected)} raw rows")

    # Clean and deduplicate
    seen = set()
    cleaned = []
    for row in collected:
        inst = " ".join(row["instruction"].split())
        out = " ".join(row["output"].split())
        # avoide the short examples
        if len(inst) < 8 or len(out) < 15:
            continue

        dedup_key = inst.lower()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        cleaned.append({"instruction": inst, "input": "", "output": out})
    # Save the Data in json file
    out_file = "embedded_train_clean.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for row in cleaned:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Done. Saved {len(cleaned)} clean examples to {out_file}")


if __name__ == "__main__":
    build_dataset()