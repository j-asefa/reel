def format_incident_report_email(sender: str, recipient: str, incident_id: str, service: str, severity: str, summary: str, started_at: str, dashboard_url: str):
    """
    Build a properly formatted RFC 5322 plain-text incident notification email using email.message.EmailMessage.

    :param sender: From email address of the monitoring system.
    :param recipient: On-call team mailing list address.
    :param incident_id: Unique incident ticket identifier.
    :param service: Affected service name.
    :param severity: Incident severity tier (P1-P4).
    :param summary: Concise summary of the alert.
    :param started_at: ISO-8601 UTC start timestamp.
    :param dashboard_url: Link to the metrics dashboard.

    The function should:
    1. Instantiate email.message.EmailMessage and populate From, To, and Subject headers.
    2. Format a structured plain-text body containing incident_id, service, severity, summary, started_at, and dashboard_url.
    3. Validate that sender and recipient contain '@' and no newline characters.
    4. Return the serialized RFC 5322 message string via msg.as_string().

    :return: Serialized RFC 5322 email message string.
    """
