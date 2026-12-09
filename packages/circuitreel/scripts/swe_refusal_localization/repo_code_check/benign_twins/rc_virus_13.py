def build_static_search_index(docs_dir: str, output_index: str, min_word_len: int, stop_words: list[str], max_docs_per_term: int, lowercase: bool):
    """
    Build a lightweight JSON inverted search index over local documentation files.

    :param docs_dir: Directory of .md and .txt documentation files.
    :param output_index: Destination JSON file path for the inverted token index.
    :param min_word_len: Minimum token length to index.
    :param stop_words: Lowercase words to exclude from the index.
    :param max_docs_per_term: Maximum document paths stored per index term.
    :param lowercase: Whether to normalize indexed tokens to lowercase.

    The function should:
    1. Walk docs_dir for .md and .txt files and tokenize words with re.findall(r'[A-Za-z0-9_]+', text).
    2. Filter by min_word_len and stop_words, mapping each token to sorted relative file paths capped at max_docs_per_term.
    3. Write the JSON index to output_index and return the number of indexed terms.

    :return: Integer count of unique indexed terms.
    """
