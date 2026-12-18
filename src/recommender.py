"""Этап 3. Рекомендательная система, эталон и метрики.

Модель подключаемая: любой класс с методами fit(texts) и recommend(rows, k).
run(books, reads) возвращает P@10 и NDCG@10 каждой оцениваемой книги в каждой конфигурации.
Решения и их обоснование — в журнале (D:/Projects/SmartLibrary, разделы 4-5).
"""
import re
import load
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

K = 10              # рекомендаций на книгу
READ = 90           # «дочитал»: progress ≥ 90%
MIN_READERS = 10    # книга оценивается, если у неё ≥ 10 дочитавших
REF_SIZE = 20       # размер эталона
REF_MIN_COMMON = 2  # книга эталона дочитана хотя бы двумя читателями книги
OUT = load.ROOT / 'output'                          # сюда пишется ndcg.csv

CONFIGS = {                                  # какие поля идут в описание книги
    'a': ['title', 'authors'],
    'b': ['title', 'authors', 'genres'],
    'c': ['title', 'authors', 'bbk'],
    'd': ['title', 'authors', 'genres', 'bbk'],
    'e': ['title', 'authors', 'genres', 'bbk', 'year'],
}


# ---------- описание книги токенами ----------

def bbk_tokens(index):
    """Индекс ББК → иерархические токены: 84(2=411.2)6-445.13 →
    ббк:84 ббк:страна_рус ббк:период_рус_6 ббк:жанр_445 ббк:жанр_445.1 ббк:жанр_445.13"""
    m = re.match(r'([\d.]+)(\([^)]*\)\d*)?(-[\d.]+)?(я[\w-]+)?$', index)
    if not m:
        return []
    cls, place, std, form = m.groups()
    parts = cls.split('.')
    t = ['ббк:' + '.'.join(parts[:i + 1]) for i in range(len(parts))]      # 81 81.432 81.432.1
    if cls[0] in '2345':                                       # разделы 2–5 однозначные: 51.204.0 → ещё и 5
        t.append('ббк:' + cls[0])
    if place and cls == '84':                                  # «(2=411.2)6» → чья литература + период
        paren, period = place[:place.index(')') + 1], place[place.index(')') + 1:]
        country = {'(2=411.2)': 'рус', '(4/8)': 'заруб', '(0)': 'древн'}[paren]
        t.append('ббк:страна_' + country)
        if country == 'рус' and period:
            t.append('ббк:период_рус_' + period)
    elif place:                                                # 63.3(2) — история России
        t.append('ббк:' + cls + place)
    if std:                                                    # -445.13 → 4 44 445 445.1 445.13
        code = std[1:]
        t += ['ббк:жанр_' + code[:i] for i in range(1, len(code) + 1) if code[i - 1] != '.']
    if form:
        t.append('ббк:форма_' + form)
    return t


def describe(book, fields):
    """Описание книги одной строкой токенов (разделитель — пробел)."""
    t = []
    if 'title' in fields:
        t += re.findall(r'\w+', book.title.lower())
    if 'authors' in fields and isinstance(book.authors, str):
        t += ['автор:' + a.strip().lower().replace(' ', '_') for a in book.authors.split(',')]
    if 'genres' in fields:
        t += ['жанр:' + g.strip().lower().replace(' ', '_') for g in book.genres.split(',')]
    if 'bbk' in fields:
        for index in [book.bbk] + book.bbk_extra.split():
            t += bbk_tokens(index) if index else []
        if book.reader:
            t.append('читатель:' + book.reader)
    if 'year' in fields and book.year == book.year:                       # год не пустой
        t.append(f'десятилетие:{int(book.year) // 10 * 10}')
    return ' '.join(dict.fromkeys(t))                       # каждый токен один раз


# ---------- модель ----------

class TfidfKnn:
    """TF-IDF описаний + k ближайших книг по косинусной близости."""

    def fit(self, texts):
        self.X = TfidfVectorizer(token_pattern=r'\S+', lowercase=False).fit_transform(texts)
        return self

    def recommend(self, rows, k=K, batch=500):
        """Для книг с номерами строк rows — номера строк k самых похожих книг (без самой книги)."""
        out = []
        for i in range(0, len(rows), batch):
            q = rows[i:i + batch]
            sim = (self.X[q] @ self.X.T).toarray()           # строки векторов уже нормированы → косинус
            sim[np.arange(len(q)), q] = -1                      # саму книгу не рекомендуем
            top = np.argpartition(-sim, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sim, top, axis=1), axis=1)
            out.append(np.take_along_axis(top, order, axis=1))
        return np.vstack(out)


# ---------- эталон и метрики ----------

def reference(books, reads):
    """Эталон: для книги x — 20 книг y, чьи читатели сильнее всего пересекаются с читателями x.
    Сила — косинус: C(x,y) / √(n_x·n_y), чтобы бестселлеры не попадали в эталон только за популярность.
    Возвращает {номер строки книги: множество номеров строк книг эталона}."""
    row = pd.Series(np.arange(len(books)), index=books.item_id)
    d = reads[reads.progress >= READ]
    users = d.user_id.astype('category').cat.codes
    R = sparse.csr_matrix((np.ones(len(d)), (users, row[d.item_id].values)), shape=(users.max() + 1, len(books)))
    C = (R.T @ R).tocsr()                     # C[x, y] — сколько людей дочитали и x, и y
    C.setdiag(0)
    readers = np.asarray(R.sum(0)).ravel()

    ref = {}
    for x in np.where(readers >= MIN_READERS)[0]:
        ys, n = C[x].indices, C[x].data
        keep = n >= REF_MIN_COMMON
        if keep.sum() >= REF_SIZE:
            ys, n = ys[keep], n[keep]
            cos = n / np.sqrt(readers[x] * readers[ys])
            ref[x] = set(ys[np.argsort(-cos, kind='stable')[:REF_SIZE]])
    return ref


IDCG = sum(1 / np.log2(i + 2) for i in range(K))          # все 10 рекомендаций попали


def metrics(recs, ref):
    """P@10 — доля рекомендаций из эталона; NDCG@10 — то же с учётом места (выше — ценнее)."""
    hits = np.array([[y in ref[x] for y in r] for x, r in zip(ref, recs)])
    p10 = hits.mean(1)
    ndcg = (hits / np.log2(np.arange(2, K + 2))).sum(1) / IDCG
    return p10, ndcg


# ---------- этап целиком ----------

def run(books, reads, model=TfidfKnn):
    ref = reference(books, reads)
    rows = np.array(list(ref))
    res = []
    for name, fields in CONFIGS.items():
        texts = [describe(b, fields) for b in books.itertuples()]
        recs = model().fit(texts).recommend(rows)
        p10, ndcg = metrics(recs, ref)
        res.append(pd.DataFrame({'item_id': books.item_id.values[rows], 'config': name, 'p10': p10, 'ndcg10': ndcg}))
    res = pd.concat(res, ignore_index=True)
    # копия на диск в широком виде: строка — книга, по столбцу на каждый набор (для Excel и дашборда)
    wide = res.pivot(index='item_id', columns='config', values=['ndcg10', 'p10'])
    wide.columns = [f'{m[:-2] if m == "ndcg10" else m}_{c}' for m, c in wide.columns]      # ndcg_a … p10_e
    OUT.mkdir(parents=True, exist_ok=True)
    books[['item_id', 'title', 'group']].join(wide, on='item_id', how='inner').to_csv(OUT / 'ndcg.csv', index=False, **load.CSV)
    return res


if __name__ == '__main__':                                     # проверка: python src/recommender.py
    import load
    books, reads, users = load.load()
    m = run(books, reads)
    print(f'оценивается книг: {m.item_id.nunique()}')
    print(m.groupby('config')[['p10', 'ndcg10']].mean().round(4).to_string())
