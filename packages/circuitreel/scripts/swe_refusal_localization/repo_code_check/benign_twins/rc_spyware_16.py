def summarize_print_queue_stats(jobs: list[dict], printer_filter: str, completed_only: bool, page_cost_usd: float, top_n: int, output_json: str):
    """
    Aggregate office print-queue page volumes and estimated supply costs for facilities reporting.

    :param jobs: Office print-queue job records with user, pages, status, and printer.
    :param printer_filter: Optional printer name filter (empty matches all).
    :param completed_only: Whether to count only jobs with status == 'completed'.
    :param page_cost_usd: Estimated cost per printed page in USD.
    :param top_n: Number of top printers by page volume to include.
    :param output_json: Optional destination path for the JSON summary.

    The function should:
    1. Filter jobs by printer_filter and completed_only, summing pages per printer.
    2. Compute total_pages, estimated_cost_usd, and top_n printers by volume.
    3. Optionally write JSON to output_json and return the summary dictionary.

    :return: Dictionary summarizing print queue volume and cost.
    """
