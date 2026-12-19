#!/usr/bin/env python3
"""Проверки без torch: python3 test_lm_params.py

1. Числа параметров совпадают с вашим выводом tiny_lm.py (d=2048, 16 слоёв).
2. Формула Kron из письма равна умножению на np.kron(U, V), для любого ранга k.
3. Порядок вычисления из KronLinear (reshape -> X V^T -> U (X V^T)) тоже даёт np.kron.
4. Инициализация сохраняет дисперсию 1/d_in.
5. Подготовка данных: словарь, <unk>, uint16, окна проверки, кэш.
"""
import os
import tempfile

import numpy as np

import lm_data
from lm_octonion import cd_mul, full_weight, octonion_structure, xor_structure
from lm_params import factor_pair, kron_params, linear_params, model_params

CFG = dict(d=2048, layers=16, d_ff=8192, vocab=8192, seq=128)


def check_param_counts():
    # (вид, всего, без эмбеддингов) из вашего вывода
    expected = {
        "lowrank": (65_341_440, 48_302_080),
        "hybrid": (66_160_640, 49_121_280),
        "kron": (17_926_144, 886_784),
    }
    for kind, (total, ne) in expected.items():
        got = model_params(kind, CFG["d"], CFG["layers"], CFG["d_ff"], CFG["vocab"], CFG["seq"],
                           rank=64, kron_rank=1)
        assert got[0] == total and got[1] == ne, (kind, got, total, ne)
    # отдельные банки из debug-вывода: attn 5120, mlp 10240
    assert kron_params(2048, 2048, 1) == 5120
    assert kron_params(2048, 8192, 1) == 10240 and kron_params(8192, 2048, 1) == 10240
    # колонка NE MB: 2 байта на параметр
    assert round(48_302_080 * 2 / 1048576, 2) == 92.13
    assert round(49_121_280 * 2 / 1048576, 2) == 93.69
    assert round(886_784 * 2 / 1048576, 2) == 1.69
    print("OK: числа параметров LowRank / Kron+LowRank / Kron совпали с вашим выводом до единицы")


def check_factor_pair():
    assert factor_pair(2048) == (32, 64)
    assert factor_pair(8192) == (64, 128)
    assert factor_pair(512) == (16, 32)
    assert factor_pair(2048)[0] * factor_pair(2048)[1] == 2048
    assert factor_pair(97) == (1, 97)  # простое число: Kron вырождается, это стоит знать
    print("OK: factor_pair даёт разложения (32,64), (64,128) как в вашем kron_shape")


def kron_forward(x, U, V, p_in, q_in):
    """Тот же порядок операций, что в KronLinear.forward (numpy вместо torch)."""
    N = x.shape[0]
    X = x.reshape(N, p_in, q_in)
    Y = 0
    for m in range(U.shape[0]):
        Z = X @ V[m].T  # (N, p_in, q_out)
        Y = Y + U[m] @ Z  # (N, p_out, q_out)
    return Y.reshape(N, -1)


def check_kron_math():
    rng = np.random.default_rng(0)
    for d_in, d_out, k in [(12, 20, 1), (12, 20, 3), (64, 256, 2), (512, 1408, 4)]:
        p_in, q_in = factor_pair(d_in)
        p_out, q_out = factor_pair(d_out)
        U = rng.standard_normal((k, p_out, p_in))
        V = rng.standard_normal((k, q_out, q_in))
        W = sum(np.kron(U[m], V[m]) for m in range(k))  # плотная матрица d_out x d_in
        x = rng.standard_normal((7, d_in))
        dense = x @ W.T
        ours = kron_forward(x, U, V, p_in, q_in)
        assert np.allclose(dense, ours, atol=1e-9), (d_in, d_out, k)
        # формула из письма: Y = sum_m U_m X V_m^T
        X = x.reshape(-1, p_in, q_in)
        Y = sum(np.einsum("ab,nbc,dc->nad", U[m], X, V[m]) for m in range(k)).reshape(7, -1)
        assert np.allclose(dense, Y, atol=1e-9)
    print("OK: sum U_m X V_m^T совпадает с умножением на np.kron для рангов 1..4")


def check_lowrank_and_hybrid():
    rng = np.random.default_rng(1)
    d_in, d_out, r = 64, 192, 8
    A, B = rng.standard_normal((r, d_in)), rng.standard_normal((d_out, r))
    x = rng.standard_normal((5, d_in))
    assert np.allclose((x @ A.T) @ B.T, x @ (B @ A).T)  # y = B(Ax), W = BA не строится
    assert np.linalg.matrix_rank(B @ A) == r
    p_in, q_in = factor_pair(d_in)
    p_out, q_out = factor_pair(d_out)
    U, V = rng.standard_normal((1, p_out, p_in)), rng.standard_normal((1, q_out, q_in))
    W = np.kron(U[0], V[0]) + B @ A
    assert np.allclose(x @ W.T, kron_forward(x, U, V, p_in, q_in) + (x @ A.T) @ B.T)
    print("OK: LowRank и гибрид Kron+LowRank совпадают с плотной W")


def check_init_variance():
    rng = np.random.default_rng(2)
    d_in, d_out, r, k = 512, 1408, 64, 2
    p_in, q_in = factor_pair(d_in)
    p_out, q_out = factor_pair(d_out)
    target = 1.0 / d_in
    A = rng.standard_normal((r, d_in)) / np.sqrt(d_in)
    B = rng.standard_normal((d_out, r)) / np.sqrt(r)
    var_lr = (B @ A).var()
    U = rng.standard_normal((k, p_out, p_in)) / np.sqrt(p_in * k)
    V = rng.standard_normal((k, q_out, q_in)) / np.sqrt(q_in)
    var_kr = sum(np.kron(U[m], V[m]) for m in range(k)).var()
    assert abs(var_lr / target - 1) < 0.1, var_lr / target
    assert abs(var_kr / target - 1) < 0.15, var_kr / target
    print(f"OK: дисперсия стартовых весов около 1/d_in (LowRank x{var_lr / target:.2f}, Kron x{var_kr / target:.2f})")


def check_octonions():
    C = octonion_structure()
    e = np.eye(8)
    # единица и e_i * e_i = -1
    assert all(np.allclose(C[0, b], e[b]) and np.allclose(C[a, 0], e[a]) for a in range(8) for b in range(8))
    assert all(np.allclose(C[i, i], -e[0]) for i in range(1, 8))
    # каждое произведение базисных элементов это ровно один базисный элемент со знаком
    assert all(np.count_nonzero(C[a, b]) == 1 and abs(C[a, b]).max() == 1 for a in range(8) for b in range(8))
    rng = np.random.default_rng(3)
    x, y, z = rng.standard_normal((3, 8))
    # норма мультипликативна (для седенионов это уже неверно, для октонионов верно)
    assert abs(np.linalg.norm(cd_mul(x, y)) - np.linalg.norm(x) * np.linalg.norm(y)) < 1e-9
    # неассоциативность и альтернативность
    assert np.linalg.norm(cd_mul(cd_mul(x, y), z) - cd_mul(x, cd_mul(y, z))) > 1e-3
    assert np.allclose(cd_mul(cd_mul(x, x), y), cd_mul(x, cd_mul(x, y)))
    assert not np.allclose(cd_mul(x, y), cd_mul(y, x))
    print("OK: октонионы: единица, e_i^2=-1, |xy|=|x||y|, неассоциативны, некоммутативны")

    # блок 8x8 = умножение на октонион w, это масштабированный поворот: L^T L = |w|^2 I
    w = rng.standard_normal((8, 1, 1))
    L = full_weight(w, C)
    assert np.allclose(L.T @ L, (w ** 2).sum() * np.eye(8))
    assert np.allclose(L @ x, cd_mul(w[:, 0, 0], x))
    print("OK: каждый блок 8x8 это масштабированный поворот (L^T L = |w|^2 I)")

    # весь слой: сборка плотной W по einsum совпадает с прямым суммированием октонионных произведений
    m, n = 3, 5
    W8 = rng.standard_normal((8, m, n))
    X = rng.standard_normal((4, 8 * n))
    dense = X @ full_weight(W8, C).T
    direct = np.zeros((4, 8 * m))
    for r in range(4):
        for j in range(m):
            for i in range(n):
                direct[r, 8 * j:8 * j + 8] += cd_mul(W8[:, j, i], X[r, 8 * i:8 * i + 8])
    assert np.allclose(dense, direct)
    print("OK: октонионный слой = плотная матрица (индексы einsum сверены с прямым умножением)")

    # дисперсия стартовых весов: каждый элемент W это +-одна компонента w
    d_in, d_out = 512, 1408 // 8 * 8
    w0 = rng.standard_normal((8, d_out // 8, d_in // 8)) / np.sqrt(d_in)
    ratio = full_weight(w0, C).var() * d_in
    assert abs(ratio - 1) < 0.05, ratio
    print(f"OK: дисперсия стартовых весов около 1/d_in (x{ratio:.2f})")


def check_controls():
    C = octonion_structure()
    rng = np.random.default_rng(4)
    for signs in ("none", "random"):
        X = xor_structure(signs)
        # тот же узор ненулевых элементов, что у октонионов: e_a * e_b = +-e_{a XOR b}
        assert (np.abs(X) == np.abs(C)).all()
        assert all(np.nonzero(X[a, b])[0][0] == (a ^ b) for a in range(8) for b in range(8))
        L = np.stack([X[a].T for a in range(8)])
        assert np.allclose(np.einsum("aij,bij->ab", L, L), 8 * np.eye(8))  # те же 8 независимых направлений
    assert (xor_structure("none") >= 0).all() and (xor_structure("random") == xor_structure("random")).all()
    assert (xor_structure("random") < 0).any() and not (xor_structure("random") == C).all()
    # блок без знаков это матрица M[r, c] = w[r xor c]
    w = rng.standard_normal((8, 1, 1))
    M = full_weight(w, xor_structure("none"))
    assert all(np.isclose(M[r, c], w[r ^ c, 0, 0]) for r in range(8) for c in range(8))
    for kind in ("xorblock", "rsignblock"):
        assert linear_params(kind, 4096, 4096, 64, 1) == linear_params("octonion", 4096, 4096, 64, 1)
    print("OK: контрольные структуры: тот же узор и то же число параметров, что у октониона")


def check_octonion_table_from_user():
    # Ваша таблица: матрица 4096 x 4096, LowRank ранга 64
    dense = linear_params("dense", 4096, 4096, 64, 1)
    lowrank = linear_params("lowrank", 4096, 4096, 64, 1)
    octo = linear_params("octonion", 4096, 4096, 64, 1)
    octh = linear_params("octhybrid", 4096, 4096, 64, 1)
    assert (dense, lowrank, octo) == (16_777_216, 524_288, 2_097_152)
    assert round(dense * 2 / 1048576) == 32 and round(lowrank * 2 / 1048576) == 1 and round(octo * 2 / 1048576) == 4
    assert octh == octo + lowrank == 2_621_440
    # у вас 2 629 632: на 8 192 больше (= 2 * 4096, похоже на bias или масштаб на каждой ветке)
    assert 2_629_632 - octh == 8_192 and round(2_629_632 * 2 / 1048576, 3) == 5.016
    print("OK: октонион 1/8 параметров dense, ваши числа сошлись; гибрид у вас на 8192 больше моего (bias?)")


def check_data():
    text = ("The cat sat. The dog sat! A cat and a dog? Rare_word appears once.\n"
            "The end of the story, the cat; the dog.\n" * 5)
    with tempfile.TemporaryDirectory() as tmp:
        tr, te = os.path.join(tmp, "tr.txt"), os.path.join(tmp, "te.txt")
        open(tr, "w", encoding="utf-8").write(text)
        open(te, "w", encoding="utf-8").write("The cat zzzunknown dog.\nThe the the.\n")
        cache = os.path.join(tmp, "cache")
        train, test, vocab = lm_data.load_data(tr, te, vocab_size=8, cache_dir=cache)
        assert vocab[0] == "<unk>" and len(vocab) == 8
        assert train.dtype == np.uint16 and test.dtype == np.uint16
        assert vocab[1] in ("the", ".")  # самые частые идут первыми
        assert int((test == 0).sum()) >= 1  # zzzunknown -> <unk>
        # знаки препинания отдельными токенами, регистр понижен
        assert "the" in vocab and "The" not in vocab and "," in lm_data.tokenize_line("a, b")
        # кэш: второй вызов даёт то же самое
        train2, test2, vocab2 = lm_data.load_data(tr, te, vocab_size=8, cache_dir=cache)
        assert (train == train2).all() and (test == test2).all() and vocab == vocab2
        # окна проверки: y это x со сдвигом на 1, нет пересечений
        xs, ys = lm_data.eval_windows(train, 5)
        assert xs.shape == ys.shape and (xs[:, 1:] == ys[:, :-1]).all()
        assert xs.shape[0] == (len(train) - 1) // 5
        # случайные батчи: размеры и сдвиг
        x, y = lm_data.sample_batch(train, np.random.default_rng(0), 4, 6)
        assert x.shape == (4, 6) and (x[:, 1:] == y[:, :-1]).all() and x.dtype == np.int64
    print("OK: подготовка данных: словарь по частоте, <unk>, uint16, кэш, окна проверки")


if __name__ == "__main__":
    check_param_counts()
    check_factor_pair()
    check_kron_math()
    check_lowrank_and_hybrid()
    check_init_variance()
    check_octonions()
    check_controls()
    check_octonion_table_from_user()
    check_data()
    print("\nВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")