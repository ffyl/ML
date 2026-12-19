#!/usr/bin/env python3
"""Тест этапа 2: compare / evaluate / ingest / predict против эталона 0.7.

Эталон: база в формате 0.7, обучение и запросы по логике Rust-кода 0.7
(candidates() с отступлением к коротким контекстам, ORDER BY hits DESC, word ASC).
Корпус синтетический (случайные тексты с повторами, заглавные буквы, кириллица,
знаки препинания, неизвестные слова в тесте).

Запуск:  cargo build && python3 tests/lang_test.py
"""
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import migration_test as mt  # noqa: E402  (схема 0.7 и обучение в стиле 0.7)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "debug", "dynamic_memory")
if os.environ.get("DM_BIN"):
    BIN = os.environ["DM_BIN"]
ORDER = 3


def make_corpus(seed, n_sent, vocab_size=600, unk_share=0.0, vocab_seed=1):
    vr = random.Random(vocab_seed)
    base = ["Router", "BGP", "EVPN", "VXLAN", "network", "route", "маршрут", "Сеть", "протокол",
            "the", "a", "of", "is", "and", "to", "uses", "для", "и", "это"]
    words = base + [f"w{i}" for i in range(vocab_size)] + [f"слово{i}" for i in range(vocab_size // 4)]
    succ = {w: vr.sample(words, vr.randint(4, 10)) for w in words}  # у каждого слова любимые соседи
    r = random.Random(seed)
    out = []
    for _ in range(n_sent):
        w = r.choice(words)
        sent = [w]
        for _ in range(r.randint(4, 14)):
            w = r.choice(succ[w]) if r.random() < 0.85 else r.choice(words)
            sent.append(f"новое{r.randint(0, 99999)}" if r.random() < unk_share else w)
            if r.random() < 0.08:
                sent.append(",")
        sent[0] = sent[0].capitalize()
        out.append(" ".join(sent).replace(" ,", ",") + r.choice([".", ".", ".", "!", "?"]))
    return "\n".join(out) + "\n"


# ----- эталон: логика 0.7 -----
def candidates(c, history, lang, limit):
    for n in range(min(ORDER, len(history)), -1, -1):
        key = ",".join(map(str, history[len(history) - n:]))
        rows = c.execute(
            """SELECT t.id,t.word,g.hits FROM ngrams g JOIN tokens t ON t.id=g.next_id
               WHERE g.language=? AND g.context=? ORDER BY g.hits DESC, t.word ASC LIMIT ?""",
            (lang, key, limit)).fetchall()
        if rows:
            return rows
    return []


def lookup(c, word, lang):
    r = c.execute("SELECT id FROM tokens WHERE language=? AND word=?", (lang, word)).fetchone()
    return r[0] if r else -1


def reference_compare(train_text, test_text, lang):
    c = sqlite3.connect(":memory:")
    c.executescript(mt.LANG_DDL)
    mt.ingest(c, train_text, "train", lang)
    trained = sum(len(s) for s in mt.sentences(train_text))
    st = dict(total=0, base_ok=0, ctx_ok=0, ctx_wins=0, base_wins=0, ties=0, fallbacks=0)
    for sent in mt.sentences(test_text):
        history = []
        for word in sent:
            if history:
                b = candidates(c, [], lang, 1)
                x = candidates(c, history, lang, 1)
                bok = bool(b) and b[0][1] == word
                xok = bool(x) and x[0][1] == word
                st["base_ok"] += bok
                st["ctx_ok"] += xok
                if bok and not xok:
                    st["base_wins"] += 1
                elif xok and not bok:
                    st["ctx_wins"] += 1
                else:
                    st["ties"] += 1
                full = ",".join(map(str, history))
                ex = c.execute("SELECT EXISTS(SELECT 1 FROM ngrams WHERE language=? AND context=?)",
                               (lang, full)).fetchone()[0]
                if not ex:
                    st["fallbacks"] += 1
                st["total"] += 1
            history.append(lookup(c, word, lang))
            if len(history) > ORDER:
                history.pop(0)
    st["trained"] = trained
    return st, c


def run(args, cwd, env=None, show=True):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run([BIN, *args], cwd=cwd, capture_output=True, text=True, env=e)
    if show:
        print(f"$ {' '.join(args)}\n{p.stdout}{p.stderr}".rstrip())
    if p.returncode != 0:
        sys.exit(f"ОШИБКА: {args[0]} завершилась с кодом {p.returncode}")
    return p.stdout


def parse_compare(out):
    g = lambda pat: int(re.search(pat, out).group(1))  # noqa: E731
    ok = re.findall(r"Верно: (\d+)/(\d+)", out)
    return dict(
        trained=g(r"Обучающих токенов: (\d+)"), total=g(r"Проверено позиций: (\d+)"),
        base_ok=int(ok[0][0]), ctx_ok=int(ok[1][0]),
        ctx_wins=g(r"контекст выиграл: (\d+)"), base_wins=g(r"baseline выиграл: (\d+)"),
        ties=g(r"Одинаковый результат: (\d+)"), fallbacks=g(r"Без полного контекста: (\d+)"))


def strip_timing(out):
    return "\n".join(l for l in out.splitlines() if not l.startswith(("Время:", "Этапы:")))


def main():
    if not os.path.exists(BIN):
        sys.exit("Сначала: cargo build")
    tmp = tempfile.mkdtemp(prefix="dm_lang_")
    train_text = make_corpus(seed=11, n_sent=4000)
    test_text = make_corpus(seed=22, n_sent=1500, unk_share=0.03)
    open(os.path.join(tmp, "train.txt"), "w", encoding="utf-8").write(train_text)
    open(os.path.join(tmp, "test.txt"), "w", encoding="utf-8").write(test_text)

    print("Считаю эталон по логике 0.7 (это занимает время)...")
    ref, old = reference_compare(train_text, test_text, "en")
    print("Эталон:", ref)

    # ---- 1. compare: числа совпадают до единицы ----
    out1 = run(["compare", "en", "train.txt", "test.txt"], tmp)
    got = parse_compare(out1)
    assert got == ref, f"compare не совпал с эталоном:\n  новый {got}\n  эталон {ref}"
    print("OK: compare совпал с эталоном 0.7 до единицы")

    # ---- 2. evaluate ----
    out2 = run(["evaluate", "en", "train.txt", "test.txt"], tmp, show=False)
    assert f"Проверено позиций: {ref['total']}" in out2 and f"Верно top-1: {ref['ctx_ok']}" in out2
    print("OK: evaluate совпал с эталоном")

    # ---- 3. результат не зависит от числа потоков ----
    a = strip_timing(run(["compare", "en", "train.txt", "test.txt"], tmp, {"RAYON_NUM_THREADS": "1"}, False))
    b = strip_timing(run(["compare", "en", "train.txt", "test.txt"], tmp, {"RAYON_NUM_THREADS": "8"}, False))
    assert a == b, "результат зависит от числа потоков"
    print("OK: 1 поток и 8 потоков дают идентичный вывод")

    assert not os.path.exists(os.path.join(tmp, "dynamic_memory_v09.db")), "compare не должен создавать базу"
    print("OK: compare и evaluate не создают и не трогают базу")

    # ---- 4. ingest: содержимое памяти совпадает с обучением по 0.7 ----
    run(["ingest", "en", "train.txt"], tmp)
    n = sqlite3.connect(os.path.join(tmp, "dynamic_memory_v09.db"))
    old_tok = {i: w for i, w in old.execute("SELECT id,word FROM tokens")}
    new_tok = {w: i for i, w in n.execute("SELECT id,canonical_key FROM memory_items WHERE item_type='TOKEN' AND language='en'")}
    assert set(old_tok.values()) == set(new_tok), "наборы токенов различаются"

    def ngram_set_old():
        s = {}
        for lg, ctx, nxt, h in old.execute("SELECT language,context,next_id,hits FROM ngrams"):
            s[(lg, tuple(old_tok[int(x)] for x in ctx.split(",")) if ctx else (), old_tok[nxt])] = h
        return s

    new_word = {i: w for w, i in new_tok.items()}

    def ngram_set_new():
        s = {}
        for lg, ctx, nxt, h in n.execute("SELECT language,context,next_item_id,hits FROM lang_ngrams"):
            s[(lg, tuple(new_word[int(x)] for x in ctx.split(",")) if ctx else (), new_word[nxt])] = h
        return s

    assert ngram_set_old() == ngram_set_new(), "n-граммы различаются"
    print(f"OK: ingest: {len(ngram_set_new())} n-грамм совпали по словам, порядку и hits")

    assoc_old = {(old_tok[a], old_tok[b]): h for a, b, h in old.execute("SELECT source_id,target_id,hits FROM associations")}
    rows = n.execute("""SELECT l.source_id,l.target_id,l.hits,l.weight,l.confidence,l.memory_zone FROM memory_links l
        JOIN memory_items r ON r.id=l.relation_id WHERE r.canonical_key='CO_OCCURS'""").fetchall()
    assoc_new = {(new_word[a], new_word[b]): h for a, b, h, w, cf, z in rows}
    assert assoc_old == assoc_new, "ассоциации различаются"
    assert all(abs(w - h / (h + 5)) < 1e-12 and cf is None and z == "EXTERNAL" for _, _, h, w, cf, z in rows)
    print(f"OK: ingest: {len(assoc_new)} ассоциаций совпали (вес hits/(hits+5), confidence пуст)")

    # порядок слов в предложениях
    old_sents = [[old_tok[int(x)] for x in t.split(",")] for (t,) in old.execute("SELECT tokens FROM sentences ORDER BY id")]
    new_sents = []
    for (item,) in n.execute("SELECT id FROM memory_items WHERE item_type='STRUCTURE' ORDER BY id"):
        new_sents.append([new_word[c] for (c,) in n.execute("SELECT child_id FROM memory_members WHERE parent_id=? ORDER BY position", (item,))])
    assert old_sents == new_sents, "порядок слов в предложениях нарушен"
    print(f"OK: ingest: {len(new_sents)} предложений, порядок слов сохранён")

    # ---- 5. predict совпадает с эталоном ----
    r = random.Random(5)
    probes = ["Router", "the", "BGP uses", "network route is", "unknownword", "слово3 и", "Сеть", "w10 w11 w12 w13"]
    probes += [" ".join(r.choice(list(old_tok.values())) for _ in range(r.randint(1, 4))) for _ in range(30)]
    for text in probes:
        toks = mt.tokenize(text)[-ORDER:]
        hist = [lookup(old, w, "en") for w in toks]
        expect = [f"{w}\t{h}" for _, w, h in candidates(old, hist, "en", 10)]
        out = run(["predict", "en", text], tmp, show=False)
        lines = [l for l in out.splitlines() if not l.startswith("Время:")]
        if not expect:
            expect = ["Нет обучающих данных для языка en."]
        assert lines == expect, f"predict не совпал для {text!r}:\n  новый {lines}\n  эталон {expect}"
    print(f"OK: predict совпал с эталоном на {len(probes)} запросах")

    # ---- 6. повторный ingest удваивает счётчики, как в 0.7 ----
    before = n.execute("SELECT SUM(hits) FROM lang_ngrams").fetchone()[0]
    n.close()
    run(["ingest", "en", "train.txt"], tmp, show=False)
    n = sqlite3.connect(os.path.join(tmp, "dynamic_memory_v09.db"))
    after = n.execute("SELECT SUM(hits) FROM lang_ngrams").fetchone()[0]
    assert after == 2 * before, (before, after)
    docs = n.execute("SELECT COUNT(*) FROM memory_sources WHERE source_type='DOCUMENT'").fetchone()[0]
    assert docs == 2
    print("OK: повторный ingest удвоил hits и добавил второй документ (поведение 0.7)")

    # ---- 7. целостность и статистика ----
    run(["verify"], tmp)
    run(["lang-stats"], tmp)
    print("\nВСЕ ПРОВЕРКИ ЭТАПА 2 ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()