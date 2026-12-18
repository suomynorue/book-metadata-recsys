"""Раздел 5. Динамика спроса: среднедневное число начатых книг по месяцам (методика ПР13).

Ряды: весь спрос и 4 художественные группы. По каждому: скользящее среднее (m = 3), индексы сезонности,
ряд без сезонности, модели (линейная, полином 2-го порядка, AR(1)), стандартная ошибка, прогноз на январь-март 2020.
run() сохраняет в output/dynamics/: months.csv (все группы, для дашборда), growth_year.csv, growth.csv,
models.csv, forecast.csv, growth.png, models.png, spros.csv (факт по всем группам и прогноз — для дашборда).
"""
import load
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.ar_model import AutoReg

OUT = load.ROOT / 'output' / 'dynamics'
SERIES = ['Весь спрос', 'Фантастика', 'Детективы и триллеры', 'Прочая проза', 'Любовная проза']


def std_err(fact, model, p):
    return np.sqrt(np.sum((fact - model) ** 2) / (len(fact) - p))


def series(y):
    """Как в ПР13: y – среднедневное по месяцам (24 значения, t = 1..24)."""
    d = pd.DataFrame({'y': y.values, 'year': y.index.year, 'month': y.index.month, 't': np.arange(1, len(y) + 1)})
    d['ma'] = d.y.rolling(3, center=True).mean()                       # скользящее среднее, m = 3
    d['ind'] = d.ma / d.groupby('year').ma.transform('mean')           # ненормированный индекс
    d['Is'] = d.groupby('month').ind.transform('mean')                 # индекс сезонности месяца
    d['ws'] = d.ma / d.Is                                              # ряд без сезонности
    return d


def models(d):
    """Три модели по ряду без сезонности: коэффициенты, стандартная ошибка, прогноз на январь-март 2020."""
    v = d.dropna(subset=['ws'])
    t, y = v.t.values, v.ws.values
    lin, pol = np.polyfit(t, y, 1), np.polyfit(t, y, 2)
    ar = AutoReg(y, lags=1).fit()
    fit = {'Линейная': np.polyval(lin, t), 'Полином': np.polyval(pol, t), 'AR(1)': np.r_[np.nan, ar.fittedvalues]}
    s = {'Линейная': std_err(y, fit['Линейная'], 2), 'Полином': std_err(y, fit['Полином'], 3),
         'AR(1)': std_err(y[1:], ar.fittedvalues, 2)}
    Is = d.groupby('month').Is.first()
    t_new = np.arange(25, 28)                                          # январь-март 2020
    const, coef = ar.params
    ar_next, last = [], y[-1]                                          # последнее значение – ноябрь 2019
    for _ in range(4):                                                 # декабрь 2019, январь-март 2020
        last = const + coef * last
        ar_next.append(last)
    trend = {'Линейная': np.polyval(lin, t_new), 'Полином': np.polyval(pol, t_new), 'AR(1)': np.array(ar_next[1:])}
    forecast = {m: trend[m] * Is.loc[[1, 2, 3]].values for m in trend}
    return v, fit, s, forecast


def run(books, reads):
    r = reads[['item_id', 'start_date']].merge(books[['item_id', 'group']], on='item_id')
    days = r.groupby(r.start_date.dt.to_period('M')).start_date.nunique()            # дней в месяце
    months = r.groupby(['group', r.start_date.dt.to_period('M')]).size().unstack(0).div(days, axis=0)
    months['Весь спрос'] = months.sum(axis=1)
    months.index = months.index.to_timestamp()
    OUT.mkdir(parents=True, exist_ok=True)
    months.round(1).to_csv(OUT / 'months.csv', **load.CSV)

    year = r.groupby([r.start_date.dt.year, 'group']).size().unstack(0)
    year['прирост, %'] = 100 * (year[2019] / year[2018] - 1)
    year.sort_values('прирост, %', ascending=False).to_csv(OUT / 'growth_year.csv', **load.CSV)

    # темп прироста к тому же месяцу прошлого года
    growth = 100 * (months[SERIES].iloc[12:].values / months[SERIES].iloc[:12].values - 1)
    growth = pd.DataFrame(growth, index=months.index[12:], columns=SERIES)
    growth.to_csv(OUT / 'growth.csv', **load.CSV)
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in SERIES:
        ax.plot(growth.index.strftime('%m.%Y'), growth[c], 'o-', lw=2.5 if c == 'Весь спрос' else 1.2, label=c)
    ax.axhline(0, color='grey', lw=.8)
    ax.set_ylabel('Темп прироста к месяцу 2018 г., %'); ax.legend(); ax.tick_params(axis='x', rotation=45)
    fig.tight_layout(); fig.savefig(OUT / 'growth.png', dpi=120); plt.close(fig)

    rows, fc = [], []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.flat, SERIES):
        d = series(months[c])
        v, fit, s, forecast = models(d)
        mean = v.ws.mean()
        rows.append({'ряд': c, 'ADF p': adfuller(d.y)[1], **{f'S {m}, %': 100 * s[m] / mean for m in s}})
        fc += [{'ряд': c, 'модель': m, 'месяц': f'{k:02d}.2020', 'прогноз': f[k - 1]} for m, f in forecast.items() for k in (1, 2, 3)]
        best = min(s, key=s.get)
        ax.plot(v.t, v.ws, 'o', color='tab:blue', ms=4, label='без сезонности')
        ax.plot(v.t, fit[best], color='tab:orange', lw=2, label='лучшая модель')
        ax.plot([25, 26, 27], forecast[best], 's--', color='tab:red', label='прогноз с сезонностью')
        ax.axvline(24.5, color='grey', lw=.8)                         # конец данных – декабрь 2019
        ax.set_title(f'{c} ({best})'); ax.set_xlabel('Месяц (1 – январь 2018)')
    axes[0, 0].set_ylabel('Книг в день'); axes[1, 0].set_ylabel('Книг в день')
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / 'models.png', dpi=120); plt.close(fig)

    res = pd.DataFrame(rows).set_index('ряд')
    res['лучшая'] = res.filter(like='S ').idxmin(axis=1).str[2:-3]
    res.to_csv(OUT / 'models.csv', **load.CSV)
    fc = pd.DataFrame(fc)
    fc.to_csv(OUT / 'forecast.csv', index=False, **load.CSV)

    # для дашборда: одна таблица «группа – месяц – факт – прогноз» (прогноз — только лучшей модели)
    fact = months.drop(columns='Весь спрос').round(1).rename_axis('месяц').reset_index() \
        .melt('месяц', var_name='group', value_name='факт')
    best = fc[fc.модель == fc.ряд.map(res['лучшая'])].copy()
    best['месяц'] = pd.to_datetime('01.' + best.месяц, format='%d.%m.%Y')
    pred = best.pivot(index='месяц', columns='ряд', values='прогноз')
    # прогноз всего спроса минус прогнозы 4 групп — чтобы без выбора группы сумма прогнозов была равна прогнозу всего спроса
    pred['остальные группы'] = pred.pop('Весь спрос') - pred.sum(axis=1)
    pred = pred.round(1).reset_index().melt('месяц', var_name='group', value_name='прогноз')
    pd.concat([fact, pred]).to_csv(OUT / 'spros.csv', index=False, **load.CSV)
    return months, year, growth, res, fc


if __name__ == '__main__':                                    # проверка: python src/dynamics.py
    books, reads, users = load.load()
    months, year, growth, res, fc = run(books, reads)
    print(res.round(3).to_string())
    print(growth.round(1).to_string())
    print(fc.pivot_table(index=['ряд', 'модель'], columns='месяц', values='прогноз').round(0).to_string())
