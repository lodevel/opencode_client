"""Project MCP processes retain Windows argv and can resolve boards dynamically."""

from opencode_client.mcp_config import build_project_tools_mcp_block


def test_explicit_archive_runs_without_a_project_root():
    block = build_project_tools_mcp_block(
        r'C:\venv\python.exe',
        r'C:\editor\project_tools.py',
        r'C:\board data\assembly.tgz',
    )
    assert block == {'project_tools': {
        'type': 'local',
        'command': [
            '/mnt/c/venv/python.exe',
            r'C:\editor\project_tools.py',
            '--odb-tgz',
            r'C:\board data\assembly.tgz',
        ],
        'enabled': True,
    }}


def test_project_root_is_passed_intact_even_before_a_board_exists():
    block = build_project_tools_mcp_block(
        r'C:\venv\python.exe',
        r'C:\editor\project_tools.py',
        '',
        project_root_win=r'C:\projects\Carte étudiée',
    )
    assert block['project_tools']['command'] == [
        '/mnt/c/venv/python.exe',
        r'C:\editor\project_tools.py',
        '--odb-tgz',
        '',
        '--project-root',
        r'C:\projects\Carte étudiée',
    ]
