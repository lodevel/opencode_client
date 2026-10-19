"""Files a request attaches (a project's PDF rule documents) ride the message as opencode file
parts, as they are, inline as data URLs: opencode itself tells a model without PDF input that
it cannot read one, and the server needs no access to the file's path."""

import base64

from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.client import OpenCodeBackend


def _parts(request):
    return OpenCodeBackend()._build_message_body("hello", request)["parts"]


def test_a_request_without_attachments_sends_its_text_alone():
    assert _parts(LLMRequest(task=LLMTask.AD_HOC_CHAT)) == [{"type": "text", "text": "hello"}]


def test_each_attachment_is_a_data_url_file_part_after_the_text(tmp_path):
    pdf = tmp_path / "board notes.pdf"
    pdf.write_bytes(b"%PDF-1.7\n\x00\xff\xfe binary")
    other = tmp_path / "pinout.pdf"
    other.write_bytes(b"%PDF-1.4")

    parts = _parts(LLMRequest(task=LLMTask.AD_HOC_CHAT, attachments=[pdf, other]))

    assert parts[0] == {"type": "text", "text": "hello"}
    assert [(p["type"], p["mime"], p["filename"]) for p in parts[1:]] == [
        ("file", "application/pdf", "board notes.pdf"), ("file", "application/pdf", "pinout.pdf")]
    for part, path in zip(parts[1:], (pdf, other)):
        prefix = "data:application/pdf;base64,"
        assert part["url"].startswith(prefix)
        assert base64.b64decode(part["url"][len(prefix):], validate=True) == path.read_bytes()
