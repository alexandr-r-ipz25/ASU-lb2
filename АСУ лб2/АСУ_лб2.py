
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import truncnorm
import csv

# Кількість символів
N = 100000

# Діапазон чисел від 00 до 99
numbers = np.arange(100)

# Генератор випадкових чисел
np.random.seed(42)

# 1. РІВНОМІРНИЙ РОЗПОДІЛ

uniform_data = np.random.randint(0, 100, N)

# Форматування чисел у вигляді 00, 01, ..., 99
uniform_symbols = [f"{x:02d}" for x in uniform_data]

# 2. НОРМАЛЬНИЙ РОЗПОДІЛ

# Середнє значення та стандартне відхилення
mu = 49.5
sigma = 16.5

# Обмежений нормальний розподіл у межах 0-99
a = (0 - 0.5 - mu) / sigma
b = (99 + 0.5 - mu) / sigma

normal_data = truncnorm.rvs(
    a, b,
    loc=mu,
    scale=sigma,
    size=N,
    random_state=42
)

# Перетворення у цілі числа
normal_data = np.clip(
    np.floor(normal_data + 0.5).astype(int),
    0, 99
)

normal_symbols = [f"{x:02d}" for x in normal_data]

# 3. МІШОК СЛІВ (СТАТИСТИКА СИМВОЛІВ)

uniform_bag = Counter(uniform_symbols)
normal_bag = Counter(normal_symbols)

print("========== РІВНОМІРНИЙ РОЗПОДІЛ ==========")
print("Кількість символів:", len(uniform_symbols))
print("Кількість унікальних символів:", len(uniform_bag))

print("\n========== НОРМАЛЬНИЙ РОЗПОДІЛ ==========")
print("Кількість символів:", len(normal_symbols))
print("Кількість унікальних символів:", len(normal_bag))

print("\nТОП-10 рівномірного розподілу:")
for symbol, count in uniform_bag.most_common(10):
    print(symbol, ":", count)

print("\nТОП-10 нормального розподілу:")
for symbol, count in normal_bag.most_common(10):
    print(symbol, ":", count)

# 4. ТЕОРЕТИЧНІ РОЗПОДІЛИ

# Теоретична кількість для рівномірного розподілу
uniform_theory = np.full(100, N / 100)

# Теоретичні ймовірності нормального розподілу
edges = np.arange(-0.5, 100.5, 1)

normal_theory_prob = (
    truncnorm.cdf(
        edges[1:], a, b, loc=mu, scale=sigma
    )
    - truncnorm.cdf(
        edges[:-1], a, b, loc=mu, scale=sigma
    )
)

normal_theory = N * normal_theory_prob

# 5. ПОБУДОВА ГІСТОГРАМ

uniform_counts = np.bincount(uniform_data, minlength=100)
normal_counts = np.bincount(normal_data, minlength=100)

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Гістограма рівномірного розподілу
axes[0].bar(
    numbers, uniform_counts,
    color="skyblue", label="Експериментальний розподіл"
)

axes[0].plot(
    numbers, uniform_theory,
    color="red", linewidth=2,
    label="Теоретичний розподіл"
)

axes[0].set_title("Рівномірний розподіл")
axes[0].set_xlabel("Символи")
axes[0].set_ylabel("Частота")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Гістограма нормального розподілу
axes[1].bar(
    numbers, normal_counts,
    color="lightgreen", label="Експериментальний розподіл"
)

axes[1].plot(
    numbers, normal_theory,
    color="red", linewidth=2,
    label="Теоретичний розподіл"
)

axes[1].set_title("Нормальний розподіл")
axes[1].set_xlabel("Символи")
axes[1].set_ylabel("Частота")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 6. ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ У CSV

with open(
    "distribution_statistics.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)
    writer.writerow([
        "Символ",
        "Рівномірний розподіл",
        "Нормальний розподіл"
    ])

    for symbol in range(100):
        key = f"{symbol:02d}"

        writer.writerow([
            key,
            uniform_bag.get(key, 0),
            normal_bag.get(key, 0)
        ])

print("\nСтатистику збережено у distribution_statistics.csv")
print("Моделювання завершено!")
