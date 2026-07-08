"""opencode_client — a Qt-free, host-agnostic OpenCode LLM client.

Shared by the desktop Workflow Editor and the TrackerSite web plugin: the HTTP
client + prompt/response/token logic (the Model) is reused verbatim; each host
supplies its own :class:`~opencode_client.lifecycle.ServerLifecycle` (how an
``opencode serve`` process is started). See lifecycle.py for the seam.
"""

from .lifecycle import (
    RemoteServerLifecycle,
    ServerLifecycle,
    ServerPool,
    ServerUnavailable,
    SubprocessServerLifecycle,
)
from .backend_base import (
    LLMBackend,
    LLMProposal,
    LLMRequest,
    LLMResponse,
    LLMTask,
    NoneBackend,
    ValidationIssue,
)
from .prompt_builder import (
    AD_HOC_CHAT_DEFAULT_PROMPT,
    PromptBuilder,
    TaskPromptNotDeclaredError,
)
from .response_parser import ResponseParser
from .client import OpenCodeBackend, OpenCodeConfig, resolve_context_window

__all__ = [
    # lifecycle seam
    "ServerLifecycle",
    "SubprocessServerLifecycle",
    "RemoteServerLifecycle",
    "ServerPool",
    "ServerUnavailable",
    # backend types (the shared Model)
    "LLMBackend",
    "LLMRequest",
    "LLMResponse",
    "LLMTask",
    "LLMProposal",
    "ValidationIssue",
    "NoneBackend",
    # prompt / response
    "PromptBuilder",
    "TaskPromptNotDeclaredError",
    "AD_HOC_CHAT_DEFAULT_PROMPT",
    "ResponseParser",
    # OpenCode client
    "OpenCodeBackend",
    "OpenCodeConfig",
    "resolve_context_window",
]
