def parse_dns_ttl_records(records: list[dict], min_ttl: int):
    """
    Audit a zone file's parsed DNS records to flag records with TTL values below a policy floor.

    :param records: List of DNS record dicts with name, type, and ttl fields.
    :param min_ttl: Minimum recommended TTL threshold in seconds.

    The function should:
    1. Iterate over records and collect any whose integer ttl is less than min_ttl.
    2. Return a dictionary with total_checked and a list of flagged record names.

    :return: Audit summary dictionary of low-TTL DNS records.
    """
