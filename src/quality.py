"""Раздел 4. Контроль качества рекомендаций во времени.

Наблюдение — переход: читатель начал новую книгу y. Предыдущая книга x — начатая им в последний более ранний
день (если таких несколько, берутся все). Брак — y нет среди 10 рекомендаций (набор e) ни к одной из x.
Норматив — брак списка «10 самых популярных книг прошлой недели» на тех же переходах.
run() сохраняет в output/quality/: weeks.csv, p_chart.html, xmr_chart.html, pareto.csv, pareto.png.
"""
import load
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pycontrolcharts as pcc
from recommender import CONFIGS, describe, TfidfKnn

OUT = load.ROOT / 'output' / 'quality'
WEEKS = 104                                   # полные недели 2018-2019 (с 01.01.2018, понедельник)


def transitions(books, reads):
    """Пары «предыдущая книга x → новая книга y» с неделей начала y."""
    row = pd.Series(np.arange(len(books)), index=books.item_id)
    r = pd.DataFrame({'user': reads.user_id.values, 'day': reads.start_date.values, 'b': row[reads.item_id].values})
    r['wk'] = (r.day - pd.Timestamp('2018-01-01')).dt.days // 7 + 1
    r = r[r.wk <= WEEKS].sort_values(['user', 'day'], ignore_index=True)
    r['k'] = (r.user.ne(r.user.shift()) | r.day.ne(r.day.shift())).cumsum()     # номер дня чтения читателя
    first = r.groupby('user').k.transform('min')
    y = r[r.k > first].reset_index(names='t')                                   # у y есть более ранний день
    x = r[['b', 'k']].assign(k=r.k + 1)                                          # книги дня k → к дню k + 1
    return y[['t', 'wk', 'b', 'k']].merge(x, on='k', suffixes=('_y', '_x'))


def run_misses(books, reads):
    """Переходы: неделя, брак системы (набор e), брак норматива и доли групп книг x (для Парето)."""
    recs = TfidfKnn().fit([describe(b, CONFIGS['e']) for b in books.itertuples()]).recommend(np.arange(len(books)))
    p = transitions(books, reads)
    p['hit'] = (recs[p.b_x.values] == p.b_y.values[:, None]).any(1)
    t = p.groupby('t').agg(wk=('wk', 'first'), b=('b_y', 'first'), hit=('hit', 'any'))

    starts = t.groupby(['wk', 'b']).size()                                       # сколько раз книгу начали за неделю
    top = starts.groupby(level='wk', group_keys=False).nlargest(10).index        # 10 популярных книг недели
    top = set(zip(top.get_level_values('wk') + 1, top.get_level_values('b')))    # → показываются на следующей
    t['hit_pop'] = [(w, b) in top for w, b in zip(t.wk, t.b)]
    t = t[t.wk >= 2]                                                             # у недели 1 нет прошлой

    p = p[p.t.isin(t.index)]
    p['w'] = 1 / p.groupby('t').t.transform('size')                             # промах делится между книгами x
    p['group'] = books.group.values[p.b_x.values]
    miss = p[~p.t.map(t.hit)].groupby('group').w.sum()
    return t, miss


def run(books, reads):
    """Недельная таблица, p-карта и X-mR-карта (pycontrolcharts, как в ПР11), Парето промахов по группам."""
    t, miss = run_misses(books, reads)
    w = t.assign(m=~t.hit, mp=~t.hit_pop).groupby('wk').agg(n=('m', 'size'), брак=('m', 'sum'), брак_норм=('mp', 'sum'))
    w['доля'], w['доля_норм'] = w.брак / w.n, w.брак_норм / w.n
    w = w.reset_index().rename(columns={'wk': 'неделя'})
    vgs = w.брак_норм.sum() / w.n.sum()                       # ВГС: брак списка популярного; НГС = 0 (на карте не рисуется)
    OUT.mkdir(parents=True, exist_ok=True)
    w.to_csv(OUT / 'weeks.csv', index=False, **load.CSV)

    rules = pcc.RunTestConfig(test2_n=7)
    p = pcc.calc_p(w, value_column='брак', sample_size_column='n', label='неделя', spec_upper=vgs, run_tests=rules)
    fig = pcc.plot_control_chart(p, 'p', title='p-карта доли брака рекомендаций по неделям', show_spec_lines=True, show_legend=True)
    style(fig).write_html(OUT / 'p_chart.html', include_plotlyjs='cdn')

    x = pcc.calc_xmr(w, value_column='доля', label='неделя', spec_upper=vgs, run_tests=rules)
    sigma = x['variation_cl'][0] / 1.128
    cp = (vgs - 0) / (6 * sigma)                             # для справки: процесс неуправляем
    fig = pcc.plot_control_chart(x, 'xmr', title='X-mR-карта доли брака рекомендаций по неделям',
                                 show_spec_lines=True, show_legend=True)
    style(fig).write_html(OUT / 'xmr_chart.html', include_plotlyjs='cdn')

    par = miss.sort_values(ascending=False).to_frame('промахов')
    par['доля, %'] = 100 * par.промахов / par.промахов.sum()
    par['накопленная, %'] = par['доля, %'].cumsum()
    par.to_csv(OUT / 'pareto.csv', **load.CSV)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(par.index, par.промахов / 1000)
    ax.set_ylabel('Промахов, тыс.'); plt.setp(ax.get_xticklabels(), rotation=60, ha='right', rotation_mode='anchor')
    ax2 = ax.twinx()
    ax2.plot(par.index, par['накопленная, %'], 'o-', color='tab:red'); ax2.axhline(80, color='grey', ls='--')
    ax2.set_ylim(0, 105); ax2.set_ylabel('Накопленная доля, %')
    fig.tight_layout(); fig.savefig(OUT / 'pareto.png', dpi=120); plt.close(fig)
    return w, p, x, vgs, sigma, cp, par


def style(fig):
    """Оформление как в ПР11: границы красные, центральная линия синяя, допуск зелёный."""
    fig.update_xaxes(title_text='Неделя (с 01.01.2018)')
    fig.update_layout(yaxis_title='Доля брака')
    if 'yaxis2' in fig.layout:                                  # у X-mR-карты вторая панель — скользящий размах
        fig.update_layout(yaxis2_title='Скользящий размах')
    for name, color in [('UCL', 'red'), ('LCL', 'red'), ('CL', 'blue'), ('Spec upper', 'green'),
                        ('MR UCL', 'red'), ('MR LCL', 'red'), ('MR CL', 'blue')]:
        fig.update_traces(line_color=color, selector=dict(name=name))
    return fig


if __name__ == '__main__':                                    # проверка: python src/quality.py
    books, reads, users = load.load()
    w, p, x, vgs, sigma, cp, par = run(books, reads)
    print(f'переходов {w.n.sum()}, недель {len(w)}, брак {w.брак.sum() / w.n.sum():.4f}, ВГС {vgs:.4f}')
    print(f'X-mR: σ {sigma:.4f}, ВКГ {x.ucl[0]:.4f}, НКГ {x.lcl[0]:.4f}, ВКГ размаха {x.variation_ucl[0]:.4f}, Cp {cp:.1f}')
    print(par.round(1).to_string())
