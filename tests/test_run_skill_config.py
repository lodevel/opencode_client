"""The run_skill block hands the server the skill map file, never skill roots."""

from opencode_client.mcp_config import build_run_skill_mcp_block


def test_block_carries_the_skills_file_and_no_skill_root():
    block = build_run_skill_mcp_block(
        r'C:\venv\python.exe',
        r'C:\editor\_run_skill_mcp.py',
        r'C:\launch\opencode-1.json',
        r'C:\launch\opencode-1.skills.json',
        'secret',
    )
    command = block['run_skill']['command']
    assert command[command.index('--skills-file') + 1] == r'C:\launch\opencode-1.skills.json'
    assert '--skill-root' not in command
