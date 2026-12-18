"""
Раздел 2. Первичный анализ.

run(books, reads, users, scores) печатает и сохраняет в output/primary/:
  cleaning.csv  — что убрала очистка (п. 2.2);
  freq_*.csv    — частоты порядковых и номинальных признаков (п. 2.2);
  numeric.csv   — средние, 5 чисел, перцентили, вариация, форма, выбросы, χ² (п. 2.3–2.5);
  1_clean.png … 8_chi2.png — по рисунку на каждый пункт раздела.
Методы — как в ПР4 и ПР5.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import load

OUT = load.ROOT / 'output' / 'primary'
LOG = ('популярность книги', 'активность читателя')   # хвост до тысяч: на рисунках логарифмическая ось


def cleaning():
    """Сколько строк убрала очистка в load.py: считаем по сырым файлам."""
    items = pd.read_csv(load.DATA / 'items.csv', dtype={'year': str})
    reads = pd.read_csv(load.DATA / 'interactions.csv')
    users = pd.read_csv(load.DATA / 'users.csv')
    periodic = items.genres.str.contains('Газеты|Журнальные издания', na=False)
    year = pd.to_numeric(items.year.str.extract(r'\b(\d{4})\b')[0])
    kept = items.id[~periodic & items.genres.notna()]
    kept_reads = reads[reads.item_id.isin(kept)]
    return pd.Series({
        'книг в items.csv': len(items),
        'периодика (исключена)': periodic.sum(),
        'книги без жанров (исключены)': items.genres.isna().sum(),
        'год не указан': year.isna().sum(),
        'год позже 2019 (ошибка, обнулён)': (year > 2019).sum(),
        'прочтений в interactions.csv': len(reads),
        'прочтений исключённых книг': len(reads) - len(kept_reads),
        'повторы пары читатель–книга (лишние строки)': reads.duplicated(['user_id', 'item_id']).sum(),
        'из них у оставшихся книг': kept_reads.duplicated(['user_id', 'item_id']).sum(),
        'читателей в прочтениях': reads.user_id.nunique(),
        'из них без анкеты': (~reads.user_id.drop_duplicates().isin(users.user_id)).sum(),
        'в анкете не указан возраст': users.age.isna().sum(),
        'в анкете не указан пол': users.sex.isna().sum(),
    })


def chi2_bins(x, bins=10):
    """Наблюдаемые и ожидаемые частоты в 10 интервалах, равновероятных при N(среднее, СКО)."""
    edges = stats.norm.ppf(np.linspace(0, 1, bins + 1), x.mean(), x.std())
    return np.histogram(x, edges)[0], np.full(bins, len(x) / bins)


def numeric(x):
    """Все показатели количественного признака (п. 2.3–2.5)."""
    x = x.dropna().astype(float)
    mean, sd, med = x.mean(), x.std(), x.median()
    q1, q3 = x.quantile(.25), x.quantile(.75)
    mad = (x - med).abs().median()
    nmad = 1.4826 * mad
    chi2, p = stats.chisquare(*chi2_bins(x), ddof=2)       # 2 параметра (среднее, СКО) оценены по данным
    return pd.Series({
        'n': len(x), 'среднее': mean, 'мода': x.mode()[0],
        'мин': x.min(), 'Q1': q1, 'медиана': med, 'Q3': q3, 'макс': x.max(),
        'P95': x.quantile(.95), 'P99': x.quantile(.99),
        'размах': x.max() - x.min(), 'СКО': sd, 'V, %': sd / mean * 100,
        'осцилляция, %': (x.max() - x.min()) / mean * 100,
        'асимметрия': stats.skew(x), 'эксцесс': stats.kurtosis(x),
        'MAD': mad, 'NMAD': nmad,
        'выбросы 1,5·IQR, %': ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).mean() * 100,
        'выбросы 3·NMAD, %': ((x - med).abs() > 3 * nmad).mean() * 100 if nmad else np.nan,
        'выбросы 3σ, %': ((x - mean).abs() > 3 * sd).mean() * 100,
        'χ²': chi2, 'p (норм.)': p,
    })


# ---------- рисунки ----------

def hist(ax, name, col, **kw):
    """Гистограмма; у популярности и активности — логарифмическая ось X."""
    if name in LOG:
        ax.hist(col, bins=np.logspace(0, np.log10(col.max()), 50), edgecolor='black', **kw)
        ax.set_xscale('log')
    else:
        ax.hist(col, bins=50, edgecolor='black', **kw)


def grid(num, draw, file):
    """Сетка 3×3: по панели на каждый количественный признак."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, (name, col) in zip(axes.flat, num.items()):
        draw(ax, name, col.dropna().astype(float))
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUT / file, dpi=120)
    plt.close(fig)


def figures(clean, freq, num, table):
    # 1. очистка: было → убрано → осталось
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.5))
    b = [clean['книг в items.csv'], clean['периодика (исключена)'], clean['книги без жанров (исключены)']]
    a1.bar(['в items.csv', 'периодика', 'без жанров', 'осталось'], b + [b[0] - b[1] - b[2]],
           color=['grey', 'tab:red', 'tab:red', 'tab:blue'])
    a1.set_title('Книги')
    r = [clean['прочтений в interactions.csv'], clean['прочтений исключённых книг'], clean['из них у оставшихся книг']]
    a2.bar(['в interactions.csv', 'исключённых книг', 'повторы', 'осталось'], r + [r[0] - r[1] - r[2]],
           color=['grey', 'tab:red', 'tab:red', 'tab:blue'])
    a2.set_title('Прочтения')
    for ax in (a1, a2):
        ax.bar_label(ax.containers[0], fmt='%d')
    fig.tight_layout(); fig.savefig(OUT / '1_clean.png', dpi=120); plt.close(fig)

    # 2. частоты качественных признаков, % (столбчатые диаграммы)
    fig = plt.figure(figsize=(15, 10))
    names = {'rating': ('Оценка', {1: '1', 2: '2', 3: '3', 4: '4', 5: '5'}),
             'age': ('Возраст', None),
             'sex': ('Пол', {0: 'ж', 1: 'м'}),
             'has_author': ('Автор указан', {False: 'нет', True: 'да'})}
    for i, (key, (title, labels)) in enumerate(names.items()):
        ax = fig.add_subplot(2, 4, i + 1)
        s = freq[key].dropna().value_counts(normalize=True).sort_index() * 100   # % от указанных значений
        ax.bar([labels[k] for k in s.index] if labels else s.index, s.values, edgecolor='black')
        ax.set_title(title); ax.set_ylabel('% от указанных')
        ax.tick_params(axis='x', rotation=45 if key == 'age' else 0)
    ax = fig.add_subplot(2, 1, 2)
    s = freq['group'].value_counts(normalize=True).sort_values() * 100
    ax.barh(s.index, s.values, edgecolor='black')
    ax.set_title('Группа книги'); ax.set_xlabel('%')
    fig.tight_layout(); fig.savefig(OUT / '2_freq.png', dpi=120); plt.close(fig)

    # 3. структурные средние на гистограммах
    def center(ax, name, col):
        hist(ax, name, col, color='lightgrey')
        for v, c, lab in [(col.mean(), 'red', 'среднее'), (col.median(), 'blue', 'медиана'), (col.mode()[0], 'green', 'мода')]:
            ax.axvline(v, color=c, lw=2, label=lab)
        ax.legend(fontsize=8)
    grid(num, center, '3_center.png')

    # 4. ящики с усами (как в ПР4): 5 чисел, среднее (треугольник) и выбросы по 1,5·IQR
    def box(ax, name, col):
        ax.boxplot(col, orientation='vertical', patch_artist=True, showmeans=True, meanline=False,
                   flierprops={'markersize': 2})
        ax.set_xticks([])
        if name in LOG:
            ax.set_yscale('log')
    grid(num, box, '4_box.png')

    # 5. коэффициент вариации с порогом однородности 33%
    fig, ax = plt.subplots(figsize=(10, 5))
    v = table['V, %'].sort_values()
    ax.barh(v.index, v.values, edgecolor='black')
    ax.axvline(33, color='red', label='33% — порог однородности'); ax.legend()
    ax.bar_label(ax.containers[0], fmt='%.1f'); ax.set_xlabel('V, %')
    fig.tight_layout(); fig.savefig(OUT / '5_variation.png', dpi=120); plt.close(fig)

    # 6. форма: гистограмма плотности и нормальная кривая с теми же средним и СКО
    def shape(ax, name, col):
        x = col[col <= col.quantile(.99)] if name in LOG else col          # хвост за P99 не помещается
        ax.hist(x, bins=50, density=True, color='lightgrey', edgecolor='black')
        t = np.linspace(x.min(), x.max(), 300)
        ax.plot(t, stats.norm.pdf(t, col.mean(), col.std()), color='red', lw=2, label='нормальный закон')
        ax.legend(fontsize=8)
    grid(num, shape, '6_shape.png')

    # 7. перцентили и границы выбросов: 3σ против 3·NMAD
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, name in zip(axes, LOG):
        col, t = num[name].dropna(), table.loc[name]
        hist(ax, name, col, color='lightgrey')
        for v, c, ls, lab in [(t['среднее'] + 3 * t['СКО'], 'red', '-', 'среднее + 3σ'),
                              (t['медиана'] + 3 * t['NMAD'], 'blue', '-', 'медиана + 3·NMAD'),
                              (t['P95'], 'green', '--', 'P95'), (t['P99'], 'black', '--', 'P99')]:
            ax.axvline(v, color=c, ls=ls, lw=2, label=f'{lab} = {v:.0f}')
        ax.set_title(name); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / '7_percentiles.png', dpi=120); plt.close(fig)

    # 8. χ²: наблюдаемые и ожидаемые при нормальном законе частоты по 10 интервалам
    def chi(ax, name, col):
        obs, exp = chi2_bins(col)
        i = np.arange(1, 11)
        ax.bar(i - .2, obs, .4, label='наблюдаемая', edgecolor='black')
        ax.bar(i + .2, exp, .4, label='ожидаемая', edgecolor='black', color='orange')
        ax.set_xticks(i); ax.set_xlabel('интервал'); ax.legend(fontsize=8)
    grid(num, chi, '8_chi2.png')


def run(books, reads, users, scores):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)

    # --- п. 2.2: очистка ---
    clean = cleaning()
    clean.to_csv(OUT / 'cleaning.csv', header=['значение'], **load.CSV)
    print('ОЧИСТКА\n' + clean.to_string())

    # --- п. 2.2: частоты порядковых, номинальных и альтернативных признаков ---
    freq = {
        'rating': reads.rating,                       # пусто = оценку не ставили
        'age': users.age, 'sex': users.sex,           # пол: 1 — мужчина, 0 — женщина
        'has_author': books.has_author, 'group': books.group,
    }
    for name, col in freq.items():
        t = col.value_counts(dropna=False).to_frame('частота')
        t['доля, %'] = t['частота'] / len(col) * 100
        t.to_csv(OUT / f'freq_{name}.csv', **load.CSV)
        print(f'\n{name}\n' + t.round(1).to_string())

    # --- п. 2.3–2.5: количественные признаки ---
    e = scores[scores.config == 'e']                  # лучшая конфигурация рекомендателя
    num = {
        'прогресс, %': reads.progress,
        'оценка (где есть)': reads.rating,
        'год': books.year,
        'число жанров': books.n_genres,
        'длина названия': books.title_len,
        'популярность книги': books.readers,
        'активность читателя': reads.groupby('user_id').size(),
        'NDCG@10': e.ndcg10,
        'P@10': e.p10,
    }
    table = pd.DataFrame({name: numeric(col) for name, col in num.items()}).T
    table.to_csv(OUT / 'numeric.csv', **load.CSV)
    print('\nКОЛИЧЕСТВЕННЫЕ\n' + table.round(2).to_string())

    figures(clean, freq, num, table)
    return table


if __name__ == '__main__':                            # запуск: python src/primary.py
    import recommender
    books, reads, users = load.load()
    run(books, reads, users, recommender.run(books, reads))
