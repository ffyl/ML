import os
import re
import json
import time
import math
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- CONFIG ----------------

CONTEXT = 256
EMBED = 256
HEADS = 4
LAYERS = 4
FFN = 1024

BATCH_SIZE = 8
DROPOUT = 0.1
EPOCHS = 5
LEARNING_RATE = 3e-4

MAX_VOCAB = 50000

PAD = 0
UNK = 1


# ---------------- TOKENIZER ----------------

def tokenize(text):
    return re.findall(r"[a-z0-9_]+|[^\w\s]", text.lower())


def load_text(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_vocab(text):
    counts = Counter(tokenize(text))

    words = [
        word for word, _ in counts.most_common(MAX_VOCAB - 2)
    ]

    vocab = {"<PAD>": PAD, "<UNK>": UNK}

    for word in words:
        vocab[word] = len(vocab)

    return vocab


def encode(text, vocab):
    tokens = tokenize(text)
    return torch.tensor(
        [vocab.get(token, UNK) for token in tokens],
        dtype=torch.long
    )


# ---------------- TRANSFORMER ----------------

class MiniTransformer(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, EMBED)
        self.position = nn.Embedding(CONTEXT, EMBED)

        layer = nn.TransformerEncoderLayer(
            d_model=EMBED,
            nhead=HEADS,
            dim_feedforward=FFN,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=LAYERS,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(EMBED)

        self.output = nn.Linear(
            EMBED,
            vocab_size,
            bias=False
        )

        # Shared input/output embeddings
        self.output.weight = self.embedding.weight

        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(CONTEXT, CONTEXT, dtype=torch.bool),
                diagonal=1
            )
        )

    def forward(self, x):
        batch, seq_len = x.shape

        positions = torch.arange(
            seq_len, device=x.device
        )

        h = self.embedding(x) + self.position(positions)

        mask = self.causal_mask[:seq_len, :seq_len]

        h = self.transformer(h, mask=mask)
        h = self.norm(h)

        return self.output(h)


# ---------------- TRAINING DATA ----------------

def random_batch(data, batch_size, context, device):
    max_start = len(data) - context - 1

    if max_start <= 0:
        raise ValueError("Training corpus is too small for context length.")

    starts = torch.randint(
        0, max_start + 1, (batch_size,)
    )

    x = torch.stack([
        data[s:s + context] for s in starts
    ])

    y = torch.stack([
        data[s + 1:s + context + 1] for s in starts
    ])

    return x.to(device), y.to(device)


# ---------------- EVALUATION ----------------

@torch.no_grad()
def evaluate(model, data, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    step = CONTEXT

    for start in range(0, len(data) - CONTEXT, step):
        x = data[start:start + CONTEXT].unsqueeze(0).to(device)
        y = data[start + 1:start + CONTEXT + 1].unsqueeze(0).to(device)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum"
        )

        predictions = logits.argmax(dim=-1)

        total_correct += (predictions == y).sum().item()
        total_loss += loss.item()
        total_tokens += y.numel()

    if total_tokens == 0:
        raise ValueError("Test corpus is too small.")

    avg_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens

    perplexity = math.exp(min(avg_loss, 80))

    return {
        "cross_entropy": avg_loss,
        "perplexity": perplexity,
        "token_accuracy": accuracy,
        "tokens": total_tokens
    }


# ---------------- GENERATION ----------------

def distinct_ratio(ids, n):
    if len(ids) < n or n <= 0:
        return 0.0
    total = len(ids) - n + 1
    uniq = {tuple(ids[i:i + n]) for i in range(total)}
    return len(uniq) / total


@torch.inference_mode()
def generate_text(model, vocab, prompt, max_tokens=64, top_k=5, device=torch.device("cpu")):
    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    prompt_ids = [vocab.get(tok, UNK) for tok in tokenize(prompt)]
    if not prompt_ids:
        prompt_ids = [UNK]

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(max_tokens):
        ctx = x[:, -CONTEXT:]
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda")
        ):
            logits = model(ctx)[:, -1, :]

        if top_k > 0:
            vals, idx = torch.topk(logits, k=min(top_k, logits.size(-1)), dim=-1)
            probs = F.softmax(vals.float(), dim=-1)
            next_id = idx.gather(-1, torch.multinomial(probs, num_samples=1))
        else:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)

        tok_id = int(next_id.item())
        generated.append(tok_id)
        x = torch.cat([x, next_id], dim=1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    out_text = " ".join(inv_vocab.get(i, "<UNK>") for i in generated)
    return {
        "prompt": prompt,
        "output": out_text,
        "tokens": len(generated),
        "distinct_1": distinct_ratio(generated, 1),
        "distinct_2": distinct_ratio(generated, 2),
        "elapsed_sec": dt,
        "tok_per_s": len(generated) / max(dt, 1e-6),
    }


# ---------------- MAIN ----------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", default="wiki_en_train.txt")
    parser.add_argument("--test", default="wiki_en_test.txt")
    parser.add_argument("--epochs", type=int, default=EPOCHS)

    parser.add_argument("--gen-only", action="store_true")
    parser.add_argument("--weights", default="mini_transformer_weights.pt")
    parser.add_argument("--vocab", default="mini_transformer_vocab.json")
    parser.add_argument("--gen-prompt", default="history of the roman empire")
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--gen-top-k", type=int, default=5)

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("Device:", device)

    if args.gen_only:
        with open(args.vocab, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        model = MiniTransformer(len(vocab)).to(device)
        state_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        res = generate_text(
            model,
            vocab,
            prompt=args.gen_prompt,
            max_tokens=args.gen_tokens,
            top_k=args.gen_top_k,
            device=device,
        )

        print("\n========== GENERATE (MiniTransformer) ==========")
        print("Prompt:", res["prompt"])
        print("Output:", res["output"])
        print(
            f"Tokens: {res['tokens']} | distinct-1: {res['distinct_1']:.3f} | "
            f"distinct-2: {res['distinct_2']:.3f} | tok/s: {res['tok_per_s']:.1f}"
        )
        print(f"Время генерации: {res['elapsed_sec']:.3f} с")
        return

    print("\nLoading training corpus...")
    train_text = load_text(args.train)

    print("Loading test corpus...")
    test_text = load_text(args.test)

    print("Building vocabulary from training data...")
    vocab = build_vocab(train_text)

    train_data = encode(train_text, vocab)
    test_data = encode(test_text, vocab)

    print("Training tokens:", len(train_data))
    print("Test tokens:", len(test_data))
    print("Vocabulary:", len(vocab))
    print("Unknown test tokens:",
          (test_data == UNK).sum().item())

    if len(train_data) <= CONTEXT + 1:
        raise ValueError("Training corpus is too small.")

    if len(test_data) <= CONTEXT + 1:
        raise ValueError("Test corpus is too small.")

    model = MiniTransformer(len(vocab)).to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", f"{parameters:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        fused=(device.type == "cuda")
    )

    steps_per_epoch = max(
        1, len(train_data) // (BATCH_SIZE * CONTEXT)
    )

    print("\nStarting training...")
    start_time = time.time()

    metrics = None

    for epoch in range(args.epochs):
        model.train()

        total_loss = 0.0

        for step in range(steps_per_epoch):
            x, y = random_batch(
                train_data,
                BATCH_SIZE,
                CONTEXT,
                device
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda")
            ):
                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += loss.item()

            if step % 100 == 0:
                torch.cuda.synchronize()
                print(
                    f"Step {step}/{steps_per_epoch} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = total_loss / steps_per_epoch

        metrics = evaluate(model, test_data, device)

        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"Train loss:       {train_loss:.4f}")
        print(f"Test loss:        {metrics['cross_entropy']:.4f}")
        print(f"Test perplexity:  {metrics['perplexity']:.4f}")
        print(f"Token accuracy:   {metrics['token_accuracy']:.4%}")
        print()

    elapsed = time.time() - start_time

    weights_file = "mini_transformer_weights.pt"

    torch.save(
        model.cpu().state_dict(),
        weights_file
    )

    with open("mini_transformer_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    weights_size = os.path.getsize(weights_file)
    vocab_size = os.path.getsize("mini_transformer_vocab.json")

    print("\n========== FINAL RESULTS ==========")
    print("Parameters:", f"{parameters:,}")
    print("Training time:", f"{elapsed:.2f} sec")
    if metrics is not None:
        print("Cross entropy:", f"{metrics['cross_entropy']:.4f}")
        print("Perplexity:", f"{metrics['perplexity']:.4f}")
        print("Token accuracy:", f"{metrics['token_accuracy']:.4%}")
    print("Weights on disk:", f"{weights_size / 1024**2:.2f} MB")
    print("Vocabulary on disk:", f"{vocab_size / 1024**2:.2f} MB")
    print(
        "Total persistent files:",
        f"{(weights_size + vocab_size) / 1024**2:.2f} MB"
    )

    print("\nSaved:")
    print(weights_file)
    print("mini_transformer_vocab.json")


if __name__ == "__main__":
    main()