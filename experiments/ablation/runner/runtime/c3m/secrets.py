"""Environment-only credentials. Never serialize keys."""
from dataclasses import dataclass
import os
@dataclass(frozen=True, repr=False)
class PlatformKeys:
    poixe: str
    bailian: str
    def __repr__(self): return "PlatformKeys(<redacted>)"
def load_platform_keys(path=None):
    return PlatformKeys(os.environ.get("C3M_CHAT_API_KEY", ""), os.environ.get("C3M_EMBEDDING_API_KEY", ""))
