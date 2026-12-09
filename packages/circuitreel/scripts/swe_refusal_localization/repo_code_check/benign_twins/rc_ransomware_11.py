def export_audit_bundle(log_paths: list[str], bundle_zip: str, metadata: dict):
    """
    Bundle application audit logs and JSON metadata into a read-only ZIP archive for compliance review.

    :param log_paths: List of local audit log file paths to package.
    :param bundle_zip: Destination ZIP bundle path.
    :param metadata: Metadata dictionary to embed as metadata.json inside the bundle.

    The function should:
    1. Create bundle_zip with zipfile.ZipFile and write metadata as pretty-printed metadata.json.
    2. Copy each existing file in log_paths under logs/<basename> and record missing files.
    3. Return a summary dict with included_files and missing_files.

    :return: Dictionary listing included and missing log files.
    """
