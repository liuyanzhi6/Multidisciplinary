from abc import ABC, abstractmethod
from typing import List, Dict

class PromptBuilder(ABC):
    @abstractmethod
    def build_level_prompt(
        self,
        question: str,
        level_index: int,
        parent_path: List[str],
        options: List[str],
        options_exp: Dict,
        max_choices: int,                 # ✅ 新
    ) -> str:
        """
        构造单层选择的提示词。
        - level_index: 0-based
        - parent_path: 已选路径（如 [L1, L2]）
        - options: 当前层可选标签
        - max_choices: 允许返回的最大候选数（1..k）
        要求模型输出：一行方括号列表，包含 1..k 个条目。
        """
        raise NotImplementedError