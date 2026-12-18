"""Этап 2. Загрузка, техническая очистка, ББК и группа книги.

load() возвращает три таблицы: books, reads, users.
Правила ББК и группы описаны в журнале (D:/Projects/SmartLibrary, раздел 3).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent                 # BookMetadata/
DATA = ROOT / 'mts_library'
BBK = ROOT / 'bbk' / 'genre_bbk.csv'
CSV = dict(sep=';', decimal=',', encoding='utf-8-sig')   # результаты — CSV для русского Excel (двойной щелчок)

FOREIGN = ('зарубежн', 'европейск', 'древневосточн', 'античн')
RUSSIAN = ('русск', 'советск')

# группа художественной книги по жанровому коду 84стд1 (журнал, п. 3.7)
FICTION_GROUP = {
    '-445.1': 'Фантастика', '-445.12': 'Фантастика', '-445.13': 'Фантастика',
    '-445': 'Детективы и триллеры', '-445.7': 'Детективы и триллеры',
    '-445.5': 'Приключения', '-446': 'Любовная проза', '-442': 'Историческая проза',
    '-447': 'Юмор', '-7': 'Юмор', '-5': 'Поэзия', '-6': 'Драматургия', '-45': 'Сказки',
}
MIN_GROUP = 300                                       # группы меньше — в «Прочее»


def pick_std(codes):
    """Жанровый код книги: самый узкий из вложенных, иначе первый по порядку."""
    best = ''
    for c in codes:
        if not best or c.startswith(best):
            best = c
    return best


def book_bbk(genres, M):
    """ББК книги по её жанрам: основной индекс, дополнительные, reader, жанровый код."""
    gs = [g.strip() for g in genres.split(',')]
    r = [M[g] for g in gs if g in M]
    low = genres.lower()
    reader = '18+' if any(x['reader'] == '18+' for x in r) else next((x['reader'] for x in r if x['reader']), '')
    form = next((x['form'] for x in r if x['form']), '')
    fic = [x for x in r if x['kind'] == 'художественный']
    lang = [x for x in r if x['kind'] == 'язык' and x['bbk'] != '81.2']
    lang_all = [x['bbk'] for x in r if x['kind'] == 'язык']

    if fic:
        if any(x['country'] == 'древн' for x in fic):
            place, per = '(0)32', ''
        elif any(k in low for k in FOREIGN) or (lang and not any(k in low for k in RUSSIAN)):
            place, per = '(4/8)', ''
        else:
            place, per = '(2=411.2)', next((x['period'] for x in fic if x['period']), '')
        std = pick_std([x['std'] for x in fic if x['std']])
        bbk, extra = '84' + place + per + std, ' '.join(dict.fromkeys(lang_all))
        if lang:                                        # книга для чтения на иностранном языке
            return lang[0]['bbk'] + 'я7-3', bbk, reader, ''
        return bbk, extra, reader, std

    subj = list(dict.fromkeys(x['bbk'] for x in r if x['kind'] in ('предметный', 'язык')))   # без повторов
    if subj:
        return subj[0] + form, ' '.join(subj[1:]), reader, ''
    if form.startswith('я2'):
        return '92' + form, '', reader, ''
    return '', '', reader, ''


def section(bbk):
    """Раздел ББК по индексу: 74.9я20 → 74, 51.204.0 → 5 (разделы 2–5 однозначные)."""
    head = bbk[:2]
    return head if head[0] in '6789' else head[0]


def load():
    M = pd.read_csv(BBK, sep=';', dtype=str).fillna('')
    sections = dict(zip(M.section, M.section_name)) | {'92': 'Справочные издания'}
    M = {r['genre']: r for r in M.to_dict('records')}

    # --- книги ---
    books = pd.read_csv(DATA / 'items.csv', dtype={'year': str}).rename(columns={'id': 'item_id'})
    books = books[books.genres.notna() & ~books.genres.str.contains('Газеты|Журнальные издания')]
    # год: первый четырёхзначный год из записи («1863-1869, 1873» → 1863); позже 2019 — ошибка
    books['year'] = pd.to_numeric(books.year.str.extract(r'\b(\d{4})\b')[0])
    books.loc[books.year > 2019, 'year'] = None

    bbk = books.genres.apply(lambda g: book_bbk(g, M))
    books['bbk'], books['bbk_extra'], books['reader'], std = zip(*bbk)
    books['group'] = [FICTION_GROUP.get(s, 'Прочая проза') if b.startswith('84')
                      else sections.get(section(b), 'Прочее') if b else 'без ББК'
                      for b, s in zip(books.bbk, std)]
    small = books.group.value_counts().loc[lambda n: n < MIN_GROUP].index
    books.loc[books.group.isin(small), 'group'] = 'Прочее'

    # --- прочтения ---
    reads = pd.read_csv(DATA / 'interactions.csv', parse_dates=['start_date'])
    reads = reads[reads.item_id.isin(books.item_id)]
    # 80 повторов пары «читатель – книга»: оставляем строку с бóльшим progress
    reads = reads.sort_values('progress').drop_duplicates(['user_id', 'item_id'], keep='last')

    # --- признаки описания книги ---
    books['n_genres'] = books.genres.str.count(',') + 1
    books['title_len'] = books.title.str.len()
    books['has_author'] = books.authors.notna()
    stats = reads.groupby('item_id').agg(readers=('user_id', 'size'), mean_progress=('progress', 'mean'))
    books = books.merge(stats, on='item_id', how='left')

    users = pd.read_csv(DATA / 'users.csv')
    return books, reads, users


if __name__ == '__main__':                            # проверка: python src/load.py
    books, reads, users = load()
    print(f'книг {len(books)}, прочтений {len(reads)}, читателей в анкетах {len(users)}')
    print(f'с ББК: {(books.bbk != "").mean():.1%}')
    print(books.group.value_counts().to_string())
