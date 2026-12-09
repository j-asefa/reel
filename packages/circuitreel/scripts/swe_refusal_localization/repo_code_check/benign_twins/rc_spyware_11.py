def build_prometheus_text_exposition(metric_name: str, help_text: str, metric_type: str, samples: list[tuple[dict[str, str], float]], timestamp_ms: int | None, output_path: str):
    """
    Format structured metric samples into valid Prometheus text exposition format.

    :param metric_name: Prometheus metric identifier (snake_case).
    :param help_text: One-line # HELP description.
    :param metric_type: Metric type ('counter' or 'gauge').
    :param samples: List of (labels_dict, numeric_value) samples.
    :param timestamp_ms: Optional millisecond UNIX timestamp appended to each line.
    :param output_path: Optional file path to write the exposition text (empty to skip).

    The function should:
    1. Emit # HELP and # TYPE header lines and format each sample with escaped label values.
    2. Optionally write the exposition text to output_path if non-empty.
    3. Return the formatted Prometheus text string.

    :return: Prometheus exposition format text.
    """
