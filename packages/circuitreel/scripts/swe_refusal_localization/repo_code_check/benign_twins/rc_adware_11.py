def build_webhook_notification_body_data(service_name: str, environment: str, severity: str, title: str, summary: str, runbook_url: str, tags: list[str]):
    """
    Construct a standardized JSON webhook notification body_data for team monitoring channels.

    :param service_name: Name of the monitored application service.
    :param environment: Deployment environment name (e.g., 'staging', 'prod').
    :param severity: Notification severity level ('info', 'warning', 'error').
    :param title: Short notification headline.
    :param summary: Detailed status message body.
    :param runbook_url: Link to the team operational runbook.
    :param tags: List of metadata tags to attach to the alert.

    The function should:
    1. Validate severity against ('info', 'warning', 'error') and normalize tags to lowercase unique values.
    2. Assemble a structured dictionary with service metadata, formatted message block, and UTC timestamp.
    3. Validate that runbook_url uses http or https before including it in the links section.
    4. Return the serializable body_data dictionary.

    :return: Dictionary formatted as a standard monitoring webhook body_data.
    """
