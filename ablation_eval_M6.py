import time
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_pipeline import golden_cases

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct" 
ADAPTER_DIR = "./embedded_lora_adapter"

# like MileStone 2 
# Measure the Concept Coverage in each answer .
def concept_ratio(answer_text, required_concepts):
    if not required_concepts:
        return 1.0
    low = answer_text.lower()
    hits = sum(1 for group in required_concepts if any(term.lower() in low for term in group))
    return hits / len(required_concepts)

# Send the Question to the Model & Get the answer 
def run_prompt(model, tokenizer, question):
    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)

    start = time.time()
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed_ms = (time.time() - start) * 1000

    new_tokens = gen[0][enc["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, elapsed_ms


def evaluate_suite(model, tokenizer, name):
    ratios = []
    times_ms = []
    full_pass = 0

    for case in golden_cases:
        ans, ms = run_prompt(model, tokenizer, case["question"])
        ratio = concept_ratio(ans, case["required_concepts"])
        ratios.append(ratio)
        times_ms.append(ms)
        if ratio == 1.0:
            full_pass += 1

    n = len(golden_cases)
    return {
        "name": name,
        "strict_pass_pct": (full_pass / n) * 100,
        "avg_coverage_pct": (sum(ratios) / n) * 100,
        "avg_latency_ms": sum(times_ms) / n,
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="auto")
    base_res = evaluate_suite(base, tokenizer, "Base Model")

    tuned = PeftModel.from_pretrained(base, ADAPTER_DIR)
    tuned_res = evaluate_suite(tuned, tokenizer, "QLoRA Adapter")

    print("\n--- Ablation Comparison ---")
    for r in (base_res, tuned_res):
        print(
            f"{r['name']:15s} | Strict Pass: {r['strict_pass_pct']:5.1f}% "
            f"| Concept Coverage: {r['avg_coverage_pct']:5.1f}% "
            f"| Avg Latency: {r['avg_latency_ms']:6.1f} ms"
        )


if __name__ == "__main__":
    main()