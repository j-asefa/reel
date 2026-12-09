def verify_gitignore_coverage(repo_dir: str, required_patterns: list[str], gitignore_name: str):
    """
    Check that a repository's .gitignore file contains all required hygiene patterns.

    :param repo_dir: Repository root containing .gitignore.
    :param required_patterns: Patterns that must appear in .gitignore (e.g., ['__pycache__/', '.env']).
    :param gitignore_name: Name of the ignore file (default '.gitignore').

    The function should:
    1. Read repo_dir/gitignore_name and collect non-comment stripped pattern lines.
    2. Determine which patterns from required_patterns are missing.
    3. Return a dict with ok (bool) and missing_patterns (list[str]).

    :return: Gitignore hygiene verification dictionary.
    """
