"""Октонионный линейный слой: таблица умножения (numpy, без torch).

Идея слоя: вход и выход делятся на группы по 8 чисел, каждая группа это октонион,
а вес между группой i входа и группой j выхода это один октонион w_ji (8 чисел
вместо 64). Выход: y_j = sum_i w_ji * x_i (произведение октонионов).

Одно умножение на фиксированный октонион линейно по x, поэтому весь слой это
обычная плотная матрица, у которой каждый блок 8x8 имеет вид
    L(w) = sum_a w_a P_a,  P_a это знаковая матрица перестановки.
Неассоциативность тут не мешает: она проявляется только при цепочке из
нескольких октонионных умножений подряд, а здесь слой один.
"""
import numpy as np


def _conj(x):
    y = -x
    y[0] = x[0]
    return y


def cd_mul(x, y):
    """Произведение по Кэли-Диксону: (a,b)(c,d) = (ac - d*b, da + bc*)."""
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return np.concatenate([cd_mul(a, c) - cd_mul(_conj(d), b), cd_mul(d, a) + cd_mul(b, _conj(c))])


def octonion_structure():
    """C[a, b, c] это коэффициент при e_c в произведении e_a * e_b (всегда 0 или +-1)."""
    C = np.zeros((8, 8, 8))
    for a in range(8):
        for b in range(8):
            ea, eb = np.zeros(8), np.zeros(8)
            ea[a], eb[b] = 1.0, 1.0
            C[a, b] = cd_mul(ea, eb)
    return C


def xor_structure(signs="none", seed=0):
    """Контроль: тот же узор e_a * e_b = +-e_{a XOR b}, но без октонионных знаков
    (signs="none": блок это дьядическая свёртка) или со случайными фиксированными знаками.
    Параметров столько же, сколько у октониона. Если качество у них такое же,
    значит, важна сама привязка весов, а не октонионная алгебра."""
    C = np.zeros((8, 8, 8))
    rng = np.random.default_rng(seed)
    for a in range(8):
        for b in range(8):
            C[a, b, a ^ b] = 1.0 if signs == "none" else float(rng.choice([-1.0, 1.0]))
    return C


EINSUM = "abc,aji->jcib"  # w (8, m, n) и C (8, 8, 8) -> блоки [j, c, i, b]


def full_weight(w, C):
    """w: (8, m, n) -> плотная матрица (8m, 8n). Индексы строки (j, c), столбца (i, b)."""
    m, n = w.shape[1:]
    return np.einsum(EINSUM, C, w).reshape(8 * m, 8 * n)