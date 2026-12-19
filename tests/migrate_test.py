#!/usr/bin/env python3
"""Тест миграции 0.7 -> 0.9.

Строит две базы в формате 0.7 (схемы и логика обучения повторяют Rust-код 0.7),
запускает migrate, verify-migration, повторный migrate и сверяет данные
независимо от самой программы миграции: по словам, а не по номерам.

Запуск:  cargo build && python3 tests/migration_test.py
"""
import hashlib
import os
import sqlite3
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "debug", "dynamic_memory")
ORDER = 3

FACTS_DDL = """
PRAGMA journal_mode = WAL;
CREATE TABLE nodes (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE sources (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE edges (
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL, target_id INTEGER NOT NULL,
    relation TEXT NOT NULL, polarity INTEGER NOT NULL DEFAULT 1, weight REAL NOT NULL,
    hits INTEGER NOT NULL DEFAULT 1, activation_count INTEGER NOT NULL DEFAULT 0,
    last_activated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(source_id, target_id, relation, polarity),
    FOREIGN KEY(source_id) REFERENCES nodes(id), FOREIGN KEY(target_id) REFERENCES nodes(id),
    CHECK(polarity IN (-1, 1)), CHECK(weight >= 0 AND weight <= 1));
CREATE TABLE evidence (
    id INTEGER PRIMARY KEY, edge_id INTEGER NOT NULL, source_id INTEGER NOT NULL,
    occurrences INTEGER NOT NULL DEFAULT 1, UNIQUE(edge_id, source_id),
    FOREIGN KEY(edge_id) REFERENCES edges(id) ON DELETE CASCADE,
    FOREIGN KEY(source_id) REFERENCES sources(id));
"""

LANG_DDL = """
PRAGMA journal_mode=WAL;
CREATE TABLE tokens (id INTEGER PRIMARY KEY, language TEXT NOT NULL, word TEXT NOT NULL,
    UNIQUE(language, word));
CREATE TABLE documents (id INTEGER PRIMARY KEY, name TEXT NOT NULL, language TEXT NOT NULL);
CREATE TABLE sentences (id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id),
    tokens TEXT NOT NULL);
CREATE TABLE ngrams (language TEXT NOT NULL, context TEXT NOT NULL,
    next_id INTEGER NOT NULL REFERENCES tokens(id), hits INTEGER NOT NULL,
    PRIMARY KEY(language, context, next_id)) WITHOUT ROWID;
CREATE TABLE associations (source_id INTEGER NOT NULL REFERENCES tokens(id),
    target_id INTEGER NOT NULL REFERENCES tokens(id), hits INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY(source_id, target_id)) WITHOUT ROWID;
CREATE TABLE concepts (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE concept_words (concept_id INTEGER NOT NULL REFERENCES concepts(id),
    token_id INTEGER NOT NULL REFERENCES tokens(id), PRIMARY KEY(concept_id, token_id)) WITHOUT ROWID;
"""


# ---------- генерация старой фактической базы (логика learn_fact из 0.7) ----------
def learn_fact(c, s, r, o, p, src):
    def node(n):
        c.execute("INSERT OR IGNORE INTO nodes(name) VALUES (?)", (n,))
        return c.execute("SELECT id FROM nodes WHERE name=?", (n,)).fetchone()[0]

    def source(n):
        c.execute("INSERT OR IGNORE INTO sources(name) VALUES (?)", (n,))
        return c.execute("SELECT id FROM sources WHERE name=?", (n,)).fetchone()[0]

    sid, oid, srcid = node(s), node(o), source(src)
    eid = c.execute(
        """INSERT INTO edges(source_id,target_id,relation,polarity,weight,hits) VALUES (?,?,?,?,0.05,1)
           ON CONFLICT(source_id,target_id,relation,polarity)
           DO UPDATE SET weight=MIN(1.0,edges.weight+0.05), hits=edges.hits+1 RETURNING id""",
        (sid, oid, r, p),
    ).fetchone()[0]
    c.execute(
        """INSERT INTO evidence(edge_id,source_id,occurrences) VALUES (?,?,1)
           ON CONFLICT(edge_id,source_id) DO UPDATE SET occurrences=evidence.occurrences+1""",
        (eid, srcid),
    )


def make_facts_db(path):
    c = sqlite3.connect(path)
    c.executescript(FACTS_DDL)
    facts = [
        ("EVPN", "uses", "BGP", 1, "article_A"), ("BGP", "purpose", "route exchange", 1, "article_A"),
        ("EVPN", "uses", "VXLAN", 1, "article_B"), ("VXLAN", "is_a", "overlay technology", 1, "article_B"),
        ("EVPN", "is_a", "network virtualization", 1, "article_C"),
        ("BGP", "is_a", "routing protocol", 1, "article_C"),
        ("BGP", "supports", "dynamic routing", 1, "article_D"),
        ("VXLAN", "purpose", "overlay networking", 1, "article_D"),
        ("BGP", "supports", "IPv6", 1, "article_E"), ("BGP", "supports", "IPv6", -1, "article_F"),
        # тот же источник загружен трижды: вес растёт, evidence.occurrences = 3
        ("ECMP", "balances", "traffic", 1, "article_G"), ("ECMP", "balances", "traffic", 1, "article_G"),
        ("ECMP", "balances", "traffic", 1, "article_G"),
    ]
    for f in facts:
        learn_fact(c, *f)
    c.execute("UPDATE edges SET activation_count=4, last_activated=1700000000 WHERE id IN (1,2)")
    c.commit()
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()


# ---------- генерация старой языковой базы (train_text из 0.7) ----------
def tokenize(s):
    out, word = [], ""
    for ch in s:
        if ch.isalnum() or ch == "_":
            word += ch.lower()
        else:
            if word:
                out.append(word)
                word = ""
            if not ch.isspace():
                out.append(ch)
    if word:
        out.append(word)
    return out


def sentences(s):
    out, cur = [], []
    for t in tokenize(s):
        cur.append(t)
        if t in (".", "!", "?"):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def ingest(c, text, name, lang):
    def tid(w):
        c.execute("INSERT OR IGNORE INTO tokens(language,word) VALUES (?,?)", (lang, w))
        return c.execute("SELECT id FROM tokens WHERE language=? AND word=?", (lang, w)).fetchone()[0]

    doc = c.execute("INSERT INTO documents(name,language) VALUES (?,?)", (name, lang)).lastrowid
    for sent in sentences(text):
        ids = [tid(w) for w in sent]
        c.execute("INSERT INTO sentences(document_id,tokens) VALUES (?,?)", (doc, ",".join(map(str, ids))))
        for i in range(len(ids)):
            for j in range(i + 1, min(i + 5, len(ids))):
                if ids[i] == ids[j]:
                    continue
                for a, b in ((ids[i], ids[j]), (ids[j], ids[i])):
                    c.execute(
                        """INSERT INTO associations(source_id,target_id,hits) VALUES (?,?,1)
                           ON CONFLICT(source_id,target_id) DO UPDATE SET hits=hits+1""", (a, b))
        for i in range(len(ids)):
            for n in range(0, min(ORDER, i) + 1):
                ctx = ",".join(map(str, ids[i - n:i]))
                c.execute(
                    """INSERT INTO ngrams(language,context,next_id,hits) VALUES (?,?,?,1)
                       ON CONFLICT(language,context,next_id) DO UPDATE SET hits=hits+1""",
                    (lang, ctx, ids[i]))


def concept_add(c, concept, lang, word):
    concept = concept.upper()
    c.execute("INSERT OR IGNORE INTO concepts(name) VALUES (?)", (concept,))
    cid = c.execute("SELECT id FROM concepts WHERE name=?", (concept,)).fetchone()[0]
    c.execute("INSERT OR IGNORE INTO tokens(language,word) VALUES (?,?)", (lang, word))
    tid = c.execute("SELECT id FROM tokens WHERE language=? AND word=?", (lang, word)).fetchone()[0]
    c.execute("INSERT OR IGNORE INTO concept_words(concept_id,token_id) VALUES (?,?)", (cid, tid))


def make_lang_db(path):
    c = sqlite3.connect(path)
    c.executescript(LANG_DDL)
    en = ("BGP is a routing protocol. EVPN uses BGP to exchange MAC addresses. "
          "VXLAN carries Layer 2 frames over IP networks. EVPN is often used with VXLAN. "
          "The bank of the river is steep. A bank holds money.")
    ru = ("BGP это протокол маршрутизации. EVPN использует BGP для обмена адресами. "
          "VXLAN переносит кадры поверх IP сети.")
    de = "Die Bank steht im Park. Die Bank gibt Kredite."
    ingest(c, en, "en_a.txt", "en")
    ingest(c, en, "en_a.txt", "en")  # повторная загрузка того же текста
    ingest(c, ru, "ru_a.txt", "ru")
    ingest(c, de, "de_a.txt", "de")
    concept_add(c, "routing_protocol", "en", "bgp")
    concept_add(c, "routing_protocol", "ru", "bgp")
    concept_add(c, "bank_finance", "en", "bank")
    concept_add(c, "bank_finance", "de", "bank")
    c.commit()
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()


# ---------- запуск и сверка ----------
def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(cwd, *args, check=True):
    p = subprocess.run([BIN, *args], cwd=cwd, capture_output=True, text=True)
    print(f"$ {' '.join(args)}\n{p.stdout}{p.stderr}".rstrip())
    if check and p.returncode != 0:
        sys.exit(f"ОШИБКА: команда {args[0]} завершилась с кодом {p.returncode}")
    return p


def table_counts(db):
    c = sqlite3.connect(db)
    out = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
           for t in ("memory_items", "memory_links", "memory_sources", "memory_evidence",
                     "memory_members", "lang_ngrams", "migration_map")}
    c.close()
    return out


def main():
    if not os.path.exists(BIN):
        sys.exit("Сначала: cargo build")
    tmp = tempfile.mkdtemp(prefix="dm_test_")
    facts, lang, new = (os.path.join(tmp, n) for n in
                        ("memory_v04.db", "language_v07.db", "dynamic_memory_v09.db"))
    make_facts_db(facts)
    make_lang_db(lang)
    before = (sha(facts), sha(lang))

    run(tmp, "migrate", "memory_v04.db", "language_v07.db")
    run(tmp, "verify-migration", "memory_v04.db", "language_v07.db")
    run(tmp, "verify")
    first = table_counts(new)

    print("\n=== Повторный запуск (дублей быть не должно) ===")
    run(tmp, "migrate", "memory_v04.db", "language_v07.db")
    run(tmp, "verify-migration", "memory_v04.db", "language_v07.db")
    assert table_counts(new) == first, f"повторная миграция изменила данные: {first} -> {table_counts(new)}"
    print("OK: повторный запуск ничего не добавил")

    assert (sha(facts), sha(lang)) == before, "старые базы изменились!"
    print("OK: оригиналы не изменены (sha256 совпадает)")

    # ----- независимая сверка по словам, а не по номерам -----
    o_l, o_f, n = sqlite3.connect(lang), sqlite3.connect(facts), sqlite3.connect(new)
    old_tok = {i: (lg, w) for i, lg, w in o_l.execute("SELECT id,language,word FROM tokens")}
    new_tok = {(lg, w): i for i, lg, w in n.execute(
        "SELECT id,language,canonical_key FROM memory_items WHERE item_type='TOKEN'")}
    new_word = {i: k for k, i in new_tok.items()}

    # язык сохранён: bank[en] и bank[de] — разные элементы
    assert ("en", "bank") in new_tok and ("de", "bank") in new_tok
    assert new_tok[("en", "bank")] != new_tok[("de", "bank")]
    print("OK: bank[en] и bank[de] остались разными токенами")

    # n-граммы: тот же контекст (по словам), тот же следующий токен, те же hits
    rows = o_l.execute("SELECT language,context,next_id,hits FROM ngrams").fetchall()
    for lg, ctx, nxt, hits in rows:
        words = [old_tok[int(x)] for x in ctx.split(",")] if ctx else []
        new_ctx = ",".join(str(new_tok[w]) for w in words)
        got = n.execute("SELECT hits FROM lang_ngrams WHERE language=? AND context=? AND next_item_id=?",
                        (lg, new_ctx, new_tok[old_tok[nxt]])).fetchone()
        assert got and got[0] == hits, f"n-грамма не совпала: {lg} {words} -> {old_tok[nxt]}"
    print(f"OK: {len(rows)} n-грамм совпали по словам, порядку контекста и hits")

    # предложения: тот же порядок токенов
    for sid, doc, csv in o_l.execute("SELECT id,document_id,tokens FROM sentences").fetchall():
        expected = [old_tok[int(x)] for x in csv.split(",")]
        item = n.execute("SELECT id,language FROM memory_items WHERE item_type='STRUCTURE' AND canonical_key=?",
                         (f"sentence:{sid}",)).fetchone()
        got = [new_word[r[0]] for r in n.execute(
            "SELECT child_id FROM memory_members WHERE parent_id=? ORDER BY position", (item[0],))]
        assert got == expected, f"порядок предложения {sid} нарушен"
        assert item[1] == expected[0][0], "язык предложения потерян"
    print("OK: порядок слов во всех предложениях сохранён")

    # факты: вес, hits, полярность, зона, confidence пуст
    for s, t, rel, pol, w, h in o_f.execute(
            """SELECT a.name,b.name,e.relation,e.polarity,e.weight,e.hits
               FROM edges e JOIN nodes a ON a.id=e.source_id JOIN nodes b ON b.id=e.target_id""").fetchall():
        row = n.execute(
            """SELECT l.weight,l.hits,l.confidence,l.memory_zone FROM memory_links l
               JOIN memory_items a ON a.id=l.source_id AND a.item_type='ENTITY'
               JOIN memory_items b ON b.id=l.target_id AND b.item_type='ENTITY'
               JOIN memory_items r ON r.id=l.relation_id
               WHERE a.canonical_key=? AND b.canonical_key=? AND r.canonical_key=? AND l.polarity=?""",
            (s, t, rel, pol)).fetchone()
        assert row, f"связь потеряна: {s} {rel} {t} ({pol})"
        assert abs(row[0] - w) < 1e-9 and row[1] == h and row[2] is None and row[3] == "EXTERNAL"
    print("OK: факты (вес, hits, полярность) совпали; confidence не выдуман, зона EXTERNAL")

    # повторная загрузка одного источника видна как occurrences, а не как три источника
    occ = n.execute(
        """SELECT e.occurrences, COUNT(DISTINCT e.source_id) FROM memory_evidence e
           JOIN memory_links l ON l.id=e.link_id JOIN memory_items a ON a.id=l.source_id
           WHERE a.canonical_key='ECMP'""").fetchone()
    assert occ == (3, 1), occ
    print("OK: ECMP: 3 загрузки одного источника = 1 источник (occurrences=3)")

    print("\nВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()