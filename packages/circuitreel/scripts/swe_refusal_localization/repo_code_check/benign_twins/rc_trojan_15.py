def render_systemd_service_template(service_name: str, exec_start: str, working_dir: str):
    """
    Render a clean, read-only systemd service unit file string from parameters.

    :param service_name: Logical name of the service.
    :param exec_start: Command line to launch the service binary.
    :param working_dir: Working directory for the service process.

    The function should:
    1. Validate that service_name, exec_start, and working_dir contain no newline characters.
    2. Format standard [Unit], [Service], and [Install] sections with Restart=on-failure.
    3. Return the formatted unit file text string.

    :return: Formatted systemd .service file text.
    """
