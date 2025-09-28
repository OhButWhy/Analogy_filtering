# В основе решения использованы наработки студентов (репозиторий: https://github.com/Nek1tt/AI-development)

from word2vec_utils import load_model, find_analogy

def parse_user_input():
    """
    Парсит пользовательский ввод для аналогии.
    Слова с минусом идут в negative, остальные — в positive.
    Ввод '+' — базовая аналогия king - man + woman.
    Returns:
        tuple: (positive, negative)
    """
    s = input("Введите слова для аналогии (пример: king woman -man), либо '+' для базовой аналогии: ").strip()
    if s == '+':
        return ['king', 'woman'], ['man']
    positive = []
    negative = []
    for token in s.split():
        if token.startswith('-') and len(token) > 1:
            negative.append(token[1:])
        elif token:
            positive.append(token)
    return positive, negative

def analogy_with_filter(positive, negative, topn=10, verbose=True):
    """
    Находит аналогию с фильтрацией по наличию слова в словаре модели.

    Args:
        positive (list): список положительных слов для аналогии
        negative (list): список отрицательных слов для аналогии
        topn (int): количество возвращаемых результатов
        verbose (bool): выводить подробную информацию

    Returns:
        tuple: (слово, score, частота) или None, если подходящих слов нет
    """
    if not positive:
        if verbose:
            print("Не указаны positive слова для аналогии!")
        return None
    model = load_model()
    try:
        results = find_analogy(positive, negative, topn)
    except Exception as e:
        if verbose:
            print(f"Ошибка при поиске аналогии: {e}")
        return None
    # Перебираем результаты аналогии, ищем первое подходящее слово
    for word, score in results:
        if word in model.key_to_index:
            try:
                freq = model.get_vecattr(word, "count")
            except (AttributeError, KeyError):
                freq = 'недоступно'
            if verbose:
                print(f"Результат: {word}\n"
                      f"  - Косинусное сходство (score): {score:.4f} (чем ближе к 1, тем больше смысловая близость)\n"
                      f"  - Частота слова в корпусе: {freq} (количество вхождений в обучающем тексте)")
            return word, score, freq
        else:
            if verbose:
                print(f"Слово '{word}' отсутствует, ищем альтернативу...")
    if verbose:
        print("Нет подходящих слов в словаре.")
    return None

if __name__ == "__main__":
    topn = 10
    positive, negative = parse_user_input()
    analogy_with_filter(positive, negative, topn)
