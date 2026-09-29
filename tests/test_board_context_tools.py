"""Board snapshots must not inherit the wizard or another skill's permissions."""

import pytest

from opencode_client.backend_base import LLMRequest, LLMTask
from opencode_client.client import OpenCodeBackend, OpenCodeConfig


PROJECT_TOOLS = {
    'project_tools_list_property_fields',
    'project_tools_list_components',
    'project_tools_get_component',
    'project_tools_query_net',
    'project_tools_netlist',
    'project_tools_get_bom',
    'project_tools_list_test_points',
}


def test_board_snapshot_defaults_off_on_the_wire():
    request = LLMRequest(task=LLMTask.AD_HOC_CHAT)
    body = OpenCodeBackend()._build_message_body('hello', request)
    assert body['tools']['project_tools_board_context'] is False


@pytest.mark.parametrize('board_enabled', [False, True])
@pytest.mark.parametrize('project_enabled', [False, True])
def test_board_and_wizard_permissions_are_independent(board_enabled, project_enabled):
    request = LLMRequest(
        task=LLMTask.AD_HOC_CHAT,
        board_context_enabled=board_enabled,
        project_tools_enabled=project_enabled,
    )
    backend = OpenCodeBackend()
    tools = backend._build_message_body('What can I probe?', request)['tools']
    assert tools['project_tools_board_context'] is board_enabled
    assert {tools[name] for name in PROJECT_TOOLS} == {project_enabled}
    assert tools['pdf_tools_list_rules'] is True
    assert tools['pdf_tools_read_rule'] is True
    assert tools['read'] is False
    assert tools['bash'] is False
    assert tools['webfetch'] is False


def test_disabling_board_access_sends_an_explicit_false_on_the_next_turn():
    backend = OpenCodeBackend()
    enabled = LLMRequest(task=LLMTask.AD_HOC_CHAT, board_context_enabled=True)
    disabled = LLMRequest(task=LLMTask.AD_HOC_CHAT)
    assert backend._build_message_body('Board question', enabled)['tools'][
        'project_tools_board_context'
    ] is True
    assert backend._build_message_body('Follow-up', disabled)['tools'][
        'project_tools_board_context'
    ] is False


@pytest.mark.parametrize('board_enabled', [False, True])
def test_skill_tool_alias_cannot_override_explicit_board_permission(board_enabled):
    backend = OpenCodeBackend(OpenCodeConfig(skill_tools={
        'project_tools': ['board_context'],
        'active_skill': ['inspect'],
        'other_skill': ['inspect'],
    }))
    # Try to invert the explicit permission through the generic skill gate.
    active = ['active_skill'] + ([] if board_enabled else ['project_tools'])
    request = LLMRequest(
        task=LLMTask.AD_HOC_CHAT,
        board_context_enabled=board_enabled,
        skill_servers_enabled=active,
    )
    tools = backend._build_message_body('hello', request)['tools']
    assert tools['project_tools_board_context'] is board_enabled
    assert tools['active_skill_inspect'] is True
    assert tools['other_skill_inspect'] is False
    assert {tools[name] for name in PROJECT_TOOLS} == {False}
