"""
Раздел 3. Связи между описанием книги и качеством рекомендаций.

run(books, scores, reads, users) проверяет гипотезы и сохраняет в output/relations/:
  links.csv — Спирмен и Фехнер для H1-H3 и H5; h1.png, h2.png, h3.png, h5.png — точечные диаграммы;
  h4_groups.csv, h4_tests.csv, h4_box.png, h4_share.png — группы книг (дисперсионный анализ и χ²);
  reg_models.csv, reg.png — регрессия H1 (МНК), regression.csv, sgd.csv, sgd.png — та же регрессия через SGD;
  compare.csv, compare.png — сравнение наборов метаданных; elbow.png, clusters.csv, clusters.png — кластеризация.
H1-H4 — только художественные книги (решение 13.12, п. 1.4 отчёта).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
import load
from recommender import bbk_tokens, READ

OUT = load.ROOT / 'output' / 'relations'


def fechner(x, y):
    """Коэффициент Фехнера K = (C − H) / (C + H): C — у скольких объектов знаки отклонений x и y
    от своих средних совпали, H — разошлись."""
    s = np.sign(x - x.mean()) * np.sign(y - y.mean())
    return ((s > 0).sum() - (s < 0).sum()) / (s != 0).sum()


def link(x, y):
    rho, p = stats.spearmanr(x, y)
    return {'n': len(x), 'ρ Спирмена': rho, 'p': p, 'K Фехнера': fechner(x, y)}


def dots(x, y, xlabel, file, ylabel='NDCG@10', alpha=.15, ticks=None):
    """Точечная диаграмма: объект — точка; сдвиг по X и полупрозрачность, чтобы точки не сливались;
    красным — медиана Y на каждом значении X."""
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(x + rng.uniform(-.25, .25, len(x)), y, s=6, alpha=alpha)
    med = y.groupby(x).median()
    ax.plot(med.index, med.values, 'o-', color='red', label='медиана')
    if ticks:
        ax.set_xticks(range(1, len(ticks) + 1), ticks)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / file, dpi=120); plt.close(fig)


def run(books, scores, reads, users):
    OUT.mkdir(parents=True, exist_ok=True)
    fic = books[books.bbk.str.startswith('84')]
    ndcg = scores.pivot(index='item_id', columns='config', values='ndcg10')
    d = fic.join(ndcg, on='item_id', how='inner')               # оцениваемые художественные книги
    d['hit'] = d.item_id.map(scores[scores.config == 'c'].set_index('item_id').p10) > 0   # хоть одно попадание (набор c)

    # факторы: глубина индекса — сколько уровней ББК видит рекомендатель; рубрика — книги с тем же индексом
    d['depth'] = d.bbk.map(lambda i: len(bbk_tokens(i)))
    d['rubric'] = d.bbk.map(books.bbk.value_counts())           # считается по всему фонду
    rub = d.groupby('bbk').agg(size=('rubric', 'first'), ndcg=('c', 'median'), books=('c', 'size'),
                               group=('group', 'first'))

    readers = h5_readers(reads, users)
    res = pd.DataFrame({
        'H1: число жанров → NDCG (b)': link(d.n_genres, d.b),
        'H2: глубина индекса → NDCG (c)': link(d.depth, d.c),
        'H3: размер рубрики → медиана NDCG рубрики (c)': link(rub['size'], rub.ndcg),
        'для справки: глубина ↔ размер рубрики': link(d.depth, d.rubric),
        'H5: возраст → доля недочитанных книг': link(readers.age, readers.unread),
    }).T
    res.to_csv(OUT / 'links.csv', **load.CSV)
    print(res.round(3).to_string())
    print('\nглубина индекса:', d.depth.value_counts().sort_index().to_dict())
    print('число жанров:', d.n_genres.value_counts().sort_index().to_dict())

    dots(d.n_genres, d.b, 'число жанров', 'h1.png')
    dots(d.depth, d.c, 'глубина индекса ББК (уровней)', 'h2.png')

    # H3: рубрика — точка, размер точки — сколько её книг в оценке
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(rub['size'], rub.ndcg, s=rub.books / 5 + 10, alpha=.6, edgecolor='black')
    for idx, r in rub.nlargest(6, 'books').iterrows():
        ax.annotate(f'{r.group}\n{idx}', (r['size'], r.ndcg), fontsize=7, xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('размер рубрики (книг в фонде с таким же индексом)'); ax.set_ylabel('медиана NDCG@10 рубрики')
    fig.tight_layout(); fig.savefig(OUT / 'h3.png', dpi=120); plt.close(fig)

    dots(readers.age, readers.unread, 'возраст', 'h5.png', ylabel='доля недочитанных книг', alpha=.01, ticks=AGES)
    groups, tests = h4(d)
    models = regression(d)
    cmp = compare(d)
    prof = clusters(d, k=3)                                     # k — по методу локтя (elbow.png)
    return res, rub, groups, tests, models, cmp, prof


AGES = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']


def h5_readers(reads, users):
    """H5: читатель — объект. Доля недочитанных = книг с прогрессом < 90% / всех открытых книг
    (прогресс 0 тоже недочитана — решение 15.12). Только читатели с ≥ 5 книгами (нижний квартиль
    активности, п. 2.4): у читателя с 1-2 книгами доля бывает только 0, 50 или 100%."""
    r = (reads.progress < READ).groupby(reads.user_id).agg(['size', 'mean'])
    r = r[r['size'] >= 5].join(users.set_index('user_id').age).dropna()
    codes = {a: i + 1 for i, a in enumerate(['18_24', '25_34', '35_44', '45_54', '55_64', '65_inf'])}
    return pd.DataFrame({'age': r.age.map(codes), 'unread': r['mean']})


def h4(d):
    """H4: зависит ли качество (набор c) от группы книги. Берутся группы, где ожидаемая частота
    в таблице χ² не меньше 5 в обеих ячейках (иначе χ² неприменим)."""
    miss = 1 - d.hit.mean()                                      # доля книг без попаданий
    n = d.group.value_counts()
    d = d[d.group.isin(n[n * min(miss, 1 - miss) >= 5].index)]
    g = d.groupby('group')
    groups = pd.DataFrame({'книг': g.size(), 'доля с попаданием': g.hit.mean(),
                           'средний NDCG@10': g.c.mean(), 'медиана NDCG@10': g.c.median()}
                          ).sort_values('доля с попаданием', ascending=False)
    groups.to_csv(OUT / 'h4_groups.csv', **load.CSV)

    F, pF = stats.f_oneway(*[x.c for _, x in g])                 # дисперсионный анализ по NDCG
    table = pd.crosstab(d.group, d.hit)                          # таблица сопряжённости группа × попадание
    chi2, pc, df, expected = stats.chi2_contingency(table)
    tests = pd.Series({'книг': len(d), 'групп': len(groups), 'F': F, 'p (F)': pF,
                       'χ²': chi2, 'df': df, 'p (χ²)': pc, 'мин. ожидаемая частота': expected.min()})
    tests.to_csv(OUT / 'h4_tests.csv', header=['значение'], **load.CSV)
    print('\n' + groups.round(3).to_string() + '\n' + tests.round(4).to_string())

    order = groups.index
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([d.c[d.group == x] for x in order], orientation='vertical', patch_artist=True,
               showmeans=True, meanline=False, flierprops={'markersize': 2})
    ax.set_xticks(range(1, len(order) + 1), order, rotation=15)
    ax.set_ylabel('NDCG@10 (набор c)')
    fig.tight_layout(); fig.savefig(OUT / 'h4_box.png', dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(order, groups['доля с попаданием'] * 100, edgecolor='black')
    ax.axhline(d.hit.mean() * 100, color='red', ls='--', label='все книги')
    for i, v in enumerate(groups['доля с попаданием'] * 100):
        ax.text(i, v + 1, f'{v:.0f}%', ha='center')
    ax.set_xticks(range(len(order)), order, rotation=15)
    ax.set_ylabel('книг хотя бы с одним попаданием, %'); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'h4_share.png', dpi=120); plt.close(fig)
    return groups, tests


MODELS = {                                    # вид уравнения: признаки при коэффициентах b, c
    'линейная': lambda x: [x],
    'логарифмическая': lambda x: [np.log(x)],
    'полином 2-й степени': lambda x: [x, x ** 2],
}


def regression(d):
    """Регрессия для H1: NDCG@10 (набор b) от числа жанров, книги с 1-5 жанрами (6+ — всего 21 книга).
    Три вида уравнения по МНК, сравнение по R² и ошибке модели S (лекция 7), затем та же модель через SGD."""
    r = d[d.n_genres <= 5]
    x, y = r.n_genres.values.astype(float), r.b.values
    rows, coef = [], {}
    for name, feats in MODELS.items():
        X = np.column_stack([np.ones(len(x))] + feats(x))
        w = np.linalg.lstsq(X, y, rcond=None)[0]                 # МНК: a, b (, c)
        e = y - X @ w
        rows.append({'модель': name, 'коэффициенты': np.round(w, 4).tolist(),
                     'R²': 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                     'S': np.sqrt((e ** 2).sum() / (len(y) - len(w)))})
        coef[name] = w
    models = pd.DataFrame(rows).set_index('модель')
    k = np.arange(1, 6.)
    for name, feats in MODELS.items():                          # прогноз на 1-5 жанров
        models.loc[name, [f'прогноз {int(v)}' for v in k]] = np.column_stack([np.ones(5)] + feats(k)) @ coef[name]
    models.to_csv(OUT / 'reg_models.csv', **load.CSV)
    print('\n' + models.round(4).to_string())

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(x + rng.uniform(-.25, .25, len(x)), y, s=6, alpha=.1, label='книги')
    g = np.linspace(1, 5, 100)
    for name, feats in MODELS.items():
        ax.plot(g, np.column_stack([np.ones(100)] + feats(g)) @ coef[name], lw=2, label=name)
    ax.set_xlabel('число жанров'); ax.set_ylabel('NDCG@10 (набор b)'); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'reg.png', dpi=120); plt.close(fig)

    # SGD: данные лежат в файле в случайном порядке и читаются порциями — в памяти только одна порция
    r[['n_genres', 'b']].sample(frac=1, random_state=0).rename(columns={'n_genres': 'x', 'b': 'y'}) \
        .to_csv(OUT / 'regression.csv', index=False, **load.CSV)
    best = models['S'].idxmin()
    w, hist = sgd(OUT / 'regression.csv', MODELS[best])
    cmp = pd.DataFrame({'МНК': coef[best], 'SGD': w}, index=['a', 'b', 'c'][:len(w)])
    cmp.to_csv(OUT / 'sgd.csv', **load.CSV)
    print(f'\nSGD для модели «{best}», проходов: {len(hist) / np.ceil(len(r) / 100):.0f}:\n' + cmp.round(4).to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, n in enumerate(cmp.index):
        ax.plot(hist[:, i], label=f'{n} (SGD)')
        ax.axhline(coef[best][i], color=f'C{i}', ls='--', label=f'{n} (МНК)')
    ax.set_xlabel('шаг (порция из 100 книг)'); ax.set_ylabel('значение коэффициента'); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'sgd.png', dpi=120); plt.close(fig)
    return models


def sgd(file, feats, lr=0.05, batch=100, tol=0.01):
    """Стохастический градиентный спуск по мини-батчам (лекция 13): прогноз → ошибка → градиент →
    шаг против градиента. Файл читается порциями по batch строк; проходы по файлу повторяются,
    пока коэффициенты за проход меняются больше чем на tol (стабилизировались — стоп)."""
    w, hist, start = None, [], None
    while True:
        for chunk in pd.read_csv(file, chunksize=batch, sep=load.CSV['sep'], decimal=load.CSV['decimal']):
            X = np.column_stack([np.ones(len(chunk))] + feats(chunk.x.values.astype(float)))
            w = np.zeros(X.shape[1]) if w is None else w
            start = w if start is None else start
            error = X @ w - chunk.y.values                       # прогноз минус факт
            w = w - lr * X.T @ error / len(chunk)                 # средний градиент по порции
            hist.append(w)
        if np.abs(w - start).max() < tol:                         # за проход почти не изменились
            return w, np.array(hist)
        start = w


PAIRS = {'a → b: жанры к названию и автору': ('a', 'b'), 'a → c: ББК к названию и автору': ('a', 'c'),
         'c → b: жанры вместо ББК': ('c', 'b'), 'b → d: ББК к жанрам': ('b', 'd'), 'd → e: год': ('d', 'e')}


def compare(d):
    """Сравнение наборов на одних и тех же книгах: разность NDCG@10 по каждой книге,
    доверительный интервал средней разности X̄ ± t·S/√n (как в п. 1.4)."""
    rows = {}
    for name, (x, y) in PAIRS.items():
        diff = d[y] - d[x]
        t = stats.t.ppf(.975, len(diff) - 1)
        half = t * diff.std() / np.sqrt(len(diff))
        rows[name] = {'NDCG до': d[x].mean(), 'NDCG после': d[y].mean(), 'разность': diff.mean(),
                      'ДИ от': diff.mean() - half, 'ДИ до': diff.mean() + half}
    cmp = pd.DataFrame(rows).T
    cmp.to_csv(OUT / 'compare.csv', **load.CSV)
    print('\n' + cmp.round(4).to_string())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(cmp.index[::-1], cmp['разность'][::-1], xerr=(cmp['ДИ до'] - cmp['разность'])[::-1],
            capsize=4, edgecolor='black')
    ax.axvline(0, color='black', lw=1)
    ax.set_xlabel('средний прирост NDCG@10 на книгу (усы — доверительный интервал 95%)')
    fig.tight_layout(); fig.savefig(OUT / 'compare.png', dpi=120); plt.close(fig)
    return cmp


FEATURES = {'n_genres': 'число жанров', 'depth': 'глубина индекса', 'rubric': 'размер рубрики',
            'readers': 'популярность', 'c': 'NDCG@10 (набор c)'}


def clusters(d, k=None):
    """k-means по 5 признакам (лекция 9): стандартизация z = (x − x̄) / σ, популярность — после логарифма
    (хвост до тысяч читателей). Число кластеров — методом локтя."""
    X = d[list(FEATURES)].astype(float).assign(readers=np.log(d.readers))
    Z = (X - X.mean()) / X.std()
    inertia = {j: KMeans(j, n_init=10, random_state=0).fit(Z).inertia_ for j in range(1, 9)}
    print('\nсумма квадратов расстояний до центров:', {j: round(v) for j, v in inertia.items()})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(inertia), list(inertia.values()), 'o-')
    ax.set_xlabel('число кластеров k'); ax.set_ylabel('сумма квадратов расстояний до центров')
    fig.tight_layout(); fig.savefig(OUT / 'elbow.png', dpi=120); plt.close(fig)
    if k is None:
        return None

    d = d.assign(cluster=KMeans(k, n_init=10, random_state=0).fit(Z).labels_ + 1)
    g = d.groupby('cluster')
    prof = pd.DataFrame({'книг': g.size(), 'число жанров': g.n_genres.mean(), 'глубина индекса': g.depth.mean(),
                         'размер рубрики (медиана)': g.rubric.median(), 'популярность (медиана)': g.readers.median(),
                         'NDCG@10 (c)': g.c.mean(), 'доля с попаданием': g.hit.mean(),
                         'главная группа': g.group.agg(lambda s: f'{s.mode()[0]} ({(s == s.mode()[0]).mean():.0%})')})
    # проверка, что кластеры различаются по каждому признаку (как в ПР10)
    X = X.assign(cluster=d.cluster.values)
    prof.loc['F'] = dict(zip(prof.columns[1:6], [stats.f_oneway(*[x[f] for _, x in X.groupby('cluster')]).statistic
                                                 for f in FEATURES]))
    prof.to_csv(OUT / 'clusters.csv', **load.CSV)
    print('\n' + prof.round(3).to_string())

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (f, name) in zip(axes.flat, FEATURES.items()):
        ax.scatter(d.cluster + rng.uniform(-.25, .25, len(d)), d[f], s=4, alpha=.1)
        ax.set_xticks(range(1, k + 1)); ax.set_xlabel('кластер'); ax.set_title(name)
        if f in ('readers', 'rubric'):
            ax.set_yscale('log')
    axes.flat[-1].axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'clusters.png', dpi=120); plt.close(fig)
    return prof


if __name__ == '__main__':                            # запуск: python src/relations.py
    import recommender
    books, reads, users = load.load()
    res, rub, groups, tests, models, cmp, prof = run(books, recommender.run(books, reads), reads, users)
    print('\nрубрики:\n' + rub.sort_values('size').to_string())
