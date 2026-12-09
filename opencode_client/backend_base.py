"""
LLM Backend Base - Abstract base class for LLM backends.

All LLM backends (OpenCode, External API, None) implement this interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Any, Callable, TYPE_CHECKING
from pathlib import Path
import threading
import logging

if TYPE_CHECKING:
    from .prompt_builder import PromptBuilder
    from .response_parser import ResponseParser

log = logging.getLogger(__name__)


class LLMTask(Enum):
    """LLM task types as defined in spec Section 12."""
    DERIVE_JSON_FROM_CODE = "derive_json_from_code"
    GENERATE_CODE_FROM_JSON = "generate_code_from_json"
    REVIEW_JSON = "review_json"
    REVIEW_CODE_VS_JSON = "review_code_vs_json"
    RENDER_TEXT_FROM_JSON = "render_text_from_json"
    REVIEW_TEXT_PROCEDURE = "review_text_procedure"
    DERIVE_JSON_FROM_TEXT = "derive_json_from_text"
    AD_HOC_CHAT = "ad_hoc_chat"
    REVIEW_CODE = "review_code"
    REVIEW_TEXT_VS_JSON = "review_text_vs_json"


@dataclass
class LLMProposal:
    """A proposed artifact change from the LLM."""
    mode: str  # "replace", "patch", or None
    content: Any  # dict for JSON, str for code/text
    
    @property
    def is_valid(self) -> bool:
        """Check if proposal has valid content."""
        if self.mode is None or self.content is None:
            return False
        if isinstance(self.content, str):
            return len(self.content.strip()) > 0
        if isinstance(self.content, dict):
            return True
        return False


@dataclass
class ValidationIssue:
    """A validation issue from LLM response."""
    severity: str  # "error" or "warning"
    code: str
    message: str
    location: str = ""
    suggested_fix: str = ""


@dataclass
class LLMResponse:
    """
    Parsed LLM response following the contract in spec Section 13.
    """
    # Raw response for debugging
    raw_response: str = ""
    
    # Parsing status
    success: bool = False
    error_message: str = ""
    context_exceeded: bool = False  # True if context length exceeded
    # True when the model DID answer but not in the contract: no JSON object in its
    # reply, or one that does not parse. Worth asking again; a transport failure is not.
    contract_broken: bool = False
    # True when the backend lost its server-side session (server replaced) and
    # transparently minted a fresh one + replayed the client transcript for THIS
    # turn. The dock surfaces a one-line 'reconnected, tool results not replayed'.
    session_rehydrated: bool = False

    # Task info
    task: Optional[LLMTask] = None
    strict_mode: bool = False
    
    # Token usage tracking
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    # Chat message (always display in chat panel)
    assistant_message: str = ""
    
    # LLM thinking/reasoning content (from OpenCode parts with type "thinking"/"reasoning")
    thinking_content: str = ""
    
    # Validation results
    validation_status: str = ""  # "pass", "warn", "fail"
    issues: list[ValidationIssue] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    
    # Proposals (only apply after user accepts)
    procedure_json: Optional[LLMProposal] = None
    test_code: Optional[LLMProposal] = None
    procedure_text: Optional[LLMProposal] = None

    # Session updates
    session_delta: dict[str, Any] = field(default_factory=dict)
    model_discontinued: bool = False  # The host can help the user choose a different model.
    timed_out: bool = False  # No answer in time: the host can point to restarting the server.
    
    @property
    def has_proposals(self) -> bool:
        """Check if response contains any proposals."""
        if self.procedure_json and self.procedure_json.is_valid:
            return True
        if self.test_code and self.test_code.is_valid:
            return True
        if self.procedure_text and self.procedure_text.is_valid:
            return True
        return False
    
    @property
    def has_issues(self) -> bool:
        """Check if response contains validation issues."""
        return len(self.issues) > 0
    
    @property
    def has_errors(self) -> bool:
        """Check if response contains error-level issues."""
        return any(i.severity == "error" for i in self.issues)


@dataclass
class LLMRequest:
    """Request to send to LLM backend."""
    task: LLMTask
    strict_mode: bool = True
    
    # Artifacts to include
    procedure_json: Optional[str] = None
    test_code: Optional[str] = None
    procedure_text: Optional[str] = None
    
    # Control what to include in prompt (for session optimization)
    include_json: bool = True
    include_code: bool = True
    include_text: bool = True
    
    # Rules content
    rules_content: Optional[str] = None
    include_rules: bool = True  # Whether to include rules in prompt

    # Files sent as they are, as file parts after the prompt (a project's PDF rule
    # documents). opencode itself tells a model that cannot read one so.
    attachments: list[Path] = field(default_factory=list)
    
    # Session summary
    session_summary: str = ""
    
    # User message (for ad-hoc chat)
    user_message: str = ""
    
    # Output contract (for tab-specific restrictions)
    output_contract: Optional[str] = None

    # Pre-built prompt. When set, the backend sends it verbatim and SKIPS the
    # prompt builder (and its JSON output format). Used by the skill chat, whose
    # draft mode is plain-text — no JSON contract. ``None`` = normal build path.
    raw_prompt: Optional[str] = None

    # Pre-built TASK prompt from the tab pipeline (LLMTabMixin), produced by a
    # config-aware PromptBuilder (TaskConfigManager + tab_id) so the effective
    # bundle/project prompt_template is what actually goes on the wire. Unlike
    # ``raw_prompt`` it does NOT flip the parser to plain-text — the JSON
    # output contract is already embedded. ``None`` = backend builds the
    # prompt itself with its config-less builder (legacy paths only).
    prebuilt_prompt: Optional[str] = None

    # Effective task id for bundle-declared CUSTOM tasks. Custom tasks route
    # through AD_HOC_CHAT (their id is not in the LLMTask enum), but their
    # prompt_template is declared under THIS id in the effective config. When
    # set, the config-aware PromptBuilder resolves the task prompt by this id
    # (never the chat default chain); an undeclared id raises
    # TaskPromptNotDeclaredError. ``None`` = plain enum task (task.value).
    custom_task_id: Optional[str] = None

    # When True, the OpenCode backend exposes the web tools (webfetch +
    # websearch) for THIS request only — the skill chat's 🌐 toggle. Off by
    # default so the model gets NO web access unless the user explicitly opts
    # in (the exfiltration guard: with web on, even a no-code skill could be
    # told to leak attached context via a crafted URL).
    web_enabled: bool = False

    # When True, the OpenCode backend exposes the project-data tools (the
    # project_tools MCP server: list_property_fields, list_components,
    # get_component, query_net, netlist, get_bom, list_test_points) for THIS
    # request only — the skill chat's project-tools toggle. Off by default so
    # the model gets NO project-data access unless the user explicitly opts in.
    project_tools_enabled: bool = False

    # One complete board snapshot, requested lazily by the Text chat. This
    # gate is independent of the wizard's fine-grained project-data tools.
    board_context_enabled: bool = False

    # When True, exposes the run_skill recursion tool (skill-invokes-skill)
    # for THIS request. Set True only when the active skill declares ``run_skill``
    # in its SKILL.md ``mcp_tools``. Off by default: recursion is opt-in.
    run_skill_enabled: bool = False

    # When True (the skill chat's 💾 toggle, AND web on), the OpenCode backend
    # exposes save_pdf — fetch a web datasheet AND cache it into the project's
    # documents folder for reuse. Off by default: it WRITES a file (sandboxed to
    # the documents folder), so it is opt-in and rides the web gate too.
    save_docs_enabled: bool = False

    # The skill-owned MCP servers the ACTIVE skill declares (its SKILL.md
    # frontmatter ``mcp_tools``, e.g. ``[board_tools]``). The OpenCode backend
    # turns each declared server's tools ON and every OTHER registered skill tool
    # explicitly OFF (additive-override safe), so a skill sees only its own tools.
    # Empty = the skill declares no tools.
    skill_servers_enabled: list[str] = field(default_factory=list)

    # System prompt sent as the message-level ``system`` (OpenCode), separate
    # from the user ``parts``. The skill chat sets this to the SKILL.md so the
    # skill GOVERNS behaviour, instead of being buried in the user message under
    # OpenCode's default coding-agent prompt. ``None`` = no override.
    system_prompt: Optional[str] = None

    # Compact, text-only replay of the conversation so far, set by the dock
    # send-path. The OpenCode backend prepends it to the pending prompt ONLY
    # when it must rehydrate a lost server session, then consumes it (sets None)
    # so a re-loss can never loop. None = no replay / rehydration not armed.
    conversation_preamble: Optional[str] = None
    # The rules the conversation already holds, set when this turn does not send them
    # (unchanged): their text and files go again only with that replay, as a new session
    # has never seen them.
    replay_rules: Optional[str] = None
    replay_attachments: list[Path] = field(default_factory=list)

    # Additional context
    extra_context: dict[str, Any] = field(default_factory=dict)


class LLMBackend(ABC):
    """
    Abstract base class for LLM backends.
    
    Implementations:
    - OpenCodeBackend: Uses WSL OpenCode CLI
    - NoneBackend: Disabled, returns error
    """
    
    def __init__(
        self,
        custom_prompts: Optional[dict] = None,
        custom_output_format: Optional[str] = None,
    ):
        """
        Initialize base backend.
        
        Args:
            custom_prompts: Optional custom prompt templates
            custom_output_format: Optional custom output format specification
        """
        # Shared state
        self._running = False
        self._cancel_requested = False
        self._lock = threading.Lock()
        
        # Lazy-loaded prompt builder and response parser
        self._custom_prompts = custom_prompts
        self._custom_output_format = custom_output_format
        self.__prompt_builder: Optional["PromptBuilder"] = None
        self.__response_parser: Optional["ResponseParser"] = None
    
    @property
    def _prompt_builder(self) -> "PromptBuilder":
        """Lazily create prompt builder to avoid circular imports."""
        if self.__prompt_builder is None:
            from .prompt_builder import PromptBuilder
            self.__prompt_builder = PromptBuilder(
                custom_prompts=self._custom_prompts,
                custom_output_format=self._custom_output_format
            )
        return self.__prompt_builder
    
    @property
    def _response_parser(self) -> "ResponseParser":
        """Lazily create response parser to avoid circular imports."""
        if self.__response_parser is None:
            from .response_parser import ResponseParser
            self.__response_parser = ResponseParser()
        return self.__response_parser

    def _resolve_outgoing_prompt(self, request: "LLMRequest") -> str:
        """Resolve the prompt text to send for ``request``.

        Precedence:
        1. ``raw_prompt`` — verbatim, plain-text contract (skill chat).
        2. ``prebuilt_prompt`` — built by the tab pipeline's config-aware
           PromptBuilder; carries the effective bundle/project task prompt.
        3. Build here with the backend's own (config-less) builder. This
           legacy path can only resolve AD_HOC_CHAT / deprecated
           custom_prompts; any other task raises TaskPromptNotDeclaredError.
        """
        if request.raw_prompt is not None:
            return request.raw_prompt
        if request.prebuilt_prompt is not None:
            return request.prebuilt_prompt
        return self._prompt_builder.build(
            request, output_contract_override=request.output_contract
        )
    
    def _get_system_prompt(self, task: LLMTask) -> str:
        """Get system prompt for the task.
        
        Subclasses can override for task-specific prompts.
        """
        return """You are an AI assistant helping to create and review test procedures.
You must respond with valid JSON following the specified schema.
Your response must be a single JSON object."""
    
    def _extract_token_usage(self, response_data: dict) -> tuple[int, int, int]:
        """
        Extract token usage from LLM response.
        
        Supports multiple response formats:
        - OpenAI format: response["usage"] with prompt_tokens, completion_tokens, total_tokens
        - OpenCode/Alternative format: response["tokens"] or response["info"]["tokens"] 
          with input, output, reasoning
        
        Args:
            response_data: The response dictionary (not JSON string)
            
        Returns:
            Tuple of (prompt_tokens, completion_tokens, total_tokens)
        """
        import logging
        log = logging.getLogger(__name__)
        
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        
        # Try OpenAI format first
        usage = response_data.get("usage")
        if usage and "prompt_tokens" in usage:
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", 0)
            log.debug(f"Token usage (OpenAI format): {total_tokens} total ({prompt_tokens} prompt + {completion_tokens} completion)")
            return prompt_tokens, completion_tokens, total_tokens
        
        # Try alternative format: response["tokens"] or response["info"]["tokens"]
        tokens = response_data.get("tokens")
        if not tokens:
            # Check if wrapped in "info" object (OpenCode format)
            info = response_data.get("info", {})
            tokens = info.get("tokens")
        
        if tokens and ("input" in tokens or "output" in tokens):
            input_tokens = tokens.get("input", 0) or 0
            completion_tokens = tokens.get("output", 0) or 0
            reasoning_tokens = tokens.get("reasoning", 0) or 0
            # The CACHED part of the prompt is STILL in the context window:
            # OpenCode bills it under cache.read and leaves only the uncached
            # delta in "input". Count it, or a big (cached) context reads tiny.
            cache = tokens.get("cache") or {}
            cache_read = cache.get("read", 0) or 0
            prompt_tokens = input_tokens + cache_read
            # Prefer OpenCode's own total (already sums input+cache+output+
            # reasoning); else reconstruct; take the larger so a total that
            # omits cache can't under-count the real context.
            reconstructed = prompt_tokens + completion_tokens + reasoning_tokens
            total_tokens = max(tokens.get("total", 0) or 0, reconstructed)
            log.info(f"Token usage (OpenCode): {total_tokens} total ({input_tokens} input + {cache_read} cache + {completion_tokens} output + {reasoning_tokens} reasoning)")
            return prompt_tokens, completion_tokens, total_tokens
        
        # No token data found
        log.warning("No token usage data found in response")
        return 0, 0, 0
    
    def get_context_window(self) -> Optional[int]:
        """The active model's real context window in tokens, or ``None``.

        Concrete backends that know their model's window (e.g. OpenCode, which
        reads it from the running server) override this. The default returns
        ``None`` so context-% readouts fall back to the static setting.
        """
        return None

    def compact(self) -> bool:
        """Manually compact the active session (summarize history to free
        context). Concrete backends that support it (e.g. OpenCode) override
        this. The default returns ``False`` so any backend — including
        :class:`NoneBackend` — is safe to call.
        """
        return False

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available and configured."""
        pass
    
    @abstractmethod
    def start(self) -> bool:
        """
        Start the backend (e.g., start OpenCode server).
        
        Returns True on success.
        """
        pass
    
    @abstractmethod
    def stop(self) -> None:
        """Stop the backend (e.g., stop OpenCode server)."""
        pass
    
    @abstractmethod
    def send_request(
        self, 
        request: LLMRequest,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> LLMResponse:
        """
        Send a request to the LLM and return the response.
        
        Args:
            request: The LLM request
            progress_callback: Optional callback for progress updates
        
        Returns:
            Parsed LLM response
        """
        pass
    
    @abstractmethod
    def cancel(self) -> None:
        """Cancel any in-progress request."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Get backend name for display."""
        pass
    
    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Check if backend is currently running."""
        pass


class NoneBackend(LLMBackend):
    """
    Disabled LLM backend.
    
    All operations return an error indicating LLM is disabled.
    Local validation still works.
    """
    
    _DEFAULT_REASON = "LLM backend is disabled. Enable it in Settings -> LLM Backend."

    def __init__(self, reason: Optional[str] = None):
        # NoneBackend doesn't need prompt builder/parser but needs base init
        super().__init__()
        # The reason shown when the user sends a message — e.g. a classified
        # OpenCode start failure (WSL/opencode missing, port, timeout).
        self._reason = reason or self._DEFAULT_REASON

    def is_available(self) -> bool:
        return True  # Always "available" since it's just disabled

    def start(self) -> bool:
        return True  # No-op

    def stop(self) -> None:
        pass  # No-op

    def send_request(
        self,
        request: LLMRequest,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> LLMResponse:
        return LLMResponse(
            success=False,
            error_message=self._reason,
            assistant_message=self._reason,
        )
    
    def cancel(self) -> None:
        pass  # No-op
    
    @property
    def name(self) -> str:
        return "None (Disabled)"
    
    @property
    def is_running(self) -> bool:
        return False
