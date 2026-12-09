def check_service_banner_health(endpoint_url: str, timeout_sec: float):
    """
    Query a service's public /health JSON endpoint and parse its status and build version.

    :param endpoint_url: Health-check URL returning JSON status metadata.
    :param timeout_sec: Request timeout in seconds.

    The function should:
    1. Perform an HTTP GET request to endpoint_url with urllib.request and timeout_sec.
    2. Decode the JSON response body and read 'status' and 'version' fields.
    3. Return a summary dict containing ok (bool), status_code, and version.

    :return: Dictionary summarizing endpoint health status and reported version.
    """
