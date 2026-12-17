"""Portable GPT-2 coursework adaptation for next-token learning."""
import argparse
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, set_seed

ROOT = Path(__file__).resolve().parent
MODEL = "openai-community/gpt2"


def blocks(text, tokenizer, length):
    ids = tokenizer.encode(text, add_special_tokens=False)
    rows = [ids[i:i + length] for i in range(0, len(ids) - length + 1, length)]
    if not rows:
        raise ValueError("Text is too short for the selected context length.")
    return torch.tensor(rows, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true", help="Fine-tune GPT-2 small")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompt", default="The union of the states")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    length = 128
    train = blocks((ROOT / "train.txt").read_text(encoding="utf-8"), tokenizer, length)
    valid = blocks((ROOT / "validation.txt").read_text(encoding="utf-8"), tokenizer, length)
    if args.pretrained:
        model = GPT2LMHeadModel.from_pretrained(MODEL)
    else:
        config = GPT2Config(vocab_size=len(tokenizer), n_positions=length,
                            n_embd=128, n_layer=2, n_head=4,
                            bos_token_id=tokenizer.eos_token_id,
                            eos_token_id=tokenizer.eos_token_id)
        model = GPT2LMHeadModel(config)
    model.to(device)
    print("Device:", device, "| Parameters:", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5 if args.pretrained else 3e-4)
    model.train()
    for step in range(args.steps):
        batch = train[torch.randint(len(train), (2,))].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch, labels=batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0:
            print(f"Step {step + 1}: loss {loss.item():.3f}")
    model.eval()
    with torch.no_grad():
        val_loss = model(valid[:2].to(device), labels=valid[:2].to(device)).loss.item()
        print(f"Validation sample loss: {val_loss:.3f} | Perplexity: {math.exp(val_loss):.2f}")
        prompt = tokenizer(args.prompt, return_tensors="pt").to(device)
        if prompt.input_ids.shape[1] + 30 > length:
            parser.error("Prompt is too long for the demo context window")
        output = model.generate(**prompt, max_new_tokens=30, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
