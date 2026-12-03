import pickle


class PrefixTreeNode:
    pass

class PrefixTree:
    pass

class WordCompletor:
    pass

class NGramLanguageModel:
    pass

class TextSuggestion:
    pass


def get_text_suggester():
    with open('word_freqs.pkl', 'rb') as f:
        word_freqs = pickle.load(f)

    with open('n_gram_freq.pkl', 'rb') as f:
        n_gram_freq = pickle.load(f)

    word_completor = WordCompletor(word_freqs=word_freqs, min_wf=5)
    n_gram_model = NGramLanguageModel(n_gram_freq=n_gram_freq, n=3, min_wf=4)
    text_suggester = TextSuggestion(word_completor, n_gram_model)

    return text_suggester
