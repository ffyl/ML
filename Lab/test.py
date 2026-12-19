import json
from mini_Transf import load_text, build_vocab

text = load_text("wiki_en_train.txt")
vocab = build_vocab(text)

with open("mini_transformer_vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)

print("Saved vocab size:", len(vocab))