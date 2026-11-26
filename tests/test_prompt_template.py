"""The prompt every request carries never offers procedure.json as a proposal: the engine makes
it from procedure_text (owner, 2026-11-26: "the parser is the law"). The reply format's example
and the ad-hoc chat's default prompt name test_code and procedure_text only."""

from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.prompt_builder import AD_HOC_CHAT_DEFAULT_PROMPT, PromptBuilder


def test_the_reply_format_offers_no_procedure_json_proposal():
    fmt = PromptBuilder.DEFAULT_OUTPUT_FORMAT
    proposals = fmt[fmt.index('"proposals": {'):fmt.index('"session_delta"')]
    assert '"test_code": {' in proposals and '"procedure_text": {' in proposals
    assert "procedure_json" not in proposals
    assert "procedure.json is never proposed, the engine makes it from procedure_text" in fmt
    assert "For generation tasks" not in fmt


def test_the_ad_hoc_chat_default_prompt_names_no_procedure_json():
    assert "procedure_json" not in AD_HOC_CHAT_DEFAULT_PROMPT
    assert "Never include a proposal (test_code, procedure_text)" in AD_HOC_CHAT_DEFAULT_PROMPT


def test_an_ad_hoc_chat_prompt_carries_both():
    prompt = PromptBuilder().build(LLMRequest(task=LLMTask.AD_HOC_CHAT, user_message="hi"))
    assert AD_HOC_CHAT_DEFAULT_PROMPT.strip() in prompt and PromptBuilder.DEFAULT_OUTPUT_FORMAT in prompt
    assert '"procedure_json": {' not in prompt
