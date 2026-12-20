"""Extract literal document identifiers from the first metadata block only."""

import re


def header(lines: dict[int, str]) -> dict[str, str]:
    if lines.get(1, "").strip() != "---":
        return {}
    fields = {}
    for i in range(2, 41):
        line = lines.get(i)
        if line is None or line.strip() == "---":
            break
        name, sep, value = line.partition(":")
        if not sep or name not in {
            "id",
            "document_id",
            "revision_id",
            "document_type",
            "title",
            "created_at",
            "updated_at",
        }:
            continue
        value = value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        if name in fields or not value:
            return {}
        fields[name] = value
    doc = fields.pop("id", None)
    if doc and fields.get("document_id", doc) != doc:
        return {}
    if doc:
        fields["document_id"] = doc
    if any(
        not re.fullmatch(r"[\w.:/-]{1,200}", fields.get(k, ""))
        for k in ("document_id", "revision_id")
    ):
        return {}
    return fields
