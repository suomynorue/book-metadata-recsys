"""Раздел 6. Оркестрация пайплайна: все этапы обработки по порядку, журнал — output/pipeline.log.

Запуск: python src/main.py
"""
import time
import logging
import load, recommender, primary, relations, quality, dynamics

# журнал пайплайна (свой, чтобы туда не писали библиотеки): запись — дата, время и сообщение;
# при каждом запуске дописывается в конец файла output/pipeline.log
(load.ROOT / 'output').mkdir(exist_ok=True)
log = logging.getLogger('pipeline')
log.setLevel(logging.INFO)
file = logging.FileHandler(load.ROOT / 'output' / 'pipeline.log', encoding='utf-8')
file.setFormatter(logging.Formatter('%(asctime)s %(message)s', '%d.%m.%Y %H:%M:%S'))
log.addHandler(file)


def stage(name, func, *args):
    """Запускает этап и пишет в журнал статус и длительность. При ошибке пишет её текст и возвращает None."""
    start = time.time()
    try:
        result = func(*args)
    except Exception:
        log.exception(f'{name} – ошибка')                 # статус + полный текст ошибки
        print(f'{name} – ошибка, подробности в output/pipeline.log')
        return None
    msg = f'{name} – успешно, {time.time() - start:.0f} с'
    log.info(msg)
    print(msg)
    return result


log.info('--- запуск пайплайна ---')
data = stage('1. Загрузка и очистка (load)', load.load)
if data is not None:                                          # без данных остальные этапы не запускаются
    books, reads, users = data
    scores = stage('2. Рекомендации и NDCG (recommender)', recommender.run, books, reads)
    if scores is not None:                                    # этапам 3-4 нужны результаты рекомендаций
        stage('3. Первичный анализ (primary)', primary.run, books, reads, users, scores)
        stage('4. Связи (relations)', relations.run, books, scores, reads, users)
    stage('5. Контроль качества (quality)', quality.run, books, reads)
    stage('6. Динамика спроса (dynamics)', dynamics.run, books, reads)
log.info('--- конец ---')
