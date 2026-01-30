from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class LLMConfig:
    model_name: str
    openai_api_base: str
    temperature: float = 0.0
    timeout: Optional[float] = None  # seconds
    max_retries: int = 3             # 每层不合法时的重试次数
    term_max_len: int = 128
    max_choices_per_level: int = 3   # ✅ 新增：每层最多返回多少个候选（1..K）

    # Output contract
    strict_list_regex: str = r'^\[(?:[^\[\]\n,]{1,128})(?:,(?:[^\[\]\n,]{1,128}))*\]$'
    bracket_inner_regex: str = r'\[([^\[\]\n]*)\]'