from dataclasses import dataclass
from typing import List, Optional, Dict
import asyncio
from src.config import LLMConfig
from src.llm.base import BaseLLM4Know
from src.taxonomy.loader import Taxonomy
from src.prompts.base import PromptBuilder
from src.classifier.validator import ChoiceValidator

@dataclass
class ClassificationResult:
    paths: List[List[str]]   # e.g., [[L1a, L2b, L3c], [L1a, L2d, L3e], ...]
    raw_outputs: List[str]   # 逐层原始输出（每层可能多个分支，合并为文本）
    valid: bool

class HierarchicalClassifier:
    def __init__(self, taxonomy: Taxonomy, prompt_builder: PromptBuilder, cfg: Optional[LLMConfig] = None):
        self.taxonomy = taxonomy
        self.prompt_builder = prompt_builder
        self.cfg = cfg or LLMConfig()
        self.llm = BaseLLM4Know(self.cfg)

    def classify(self, question: str, target_depth: Optional[int] = None) -> ClassificationResult:
        depth = target_depth or self.taxonomy.depth()
        partial_paths: List[List[str]] = [[]]  # 从根开始
        raws: List[str] = []

        for level_idx in range(depth):
            next_partial_paths: List[List[str]] = []
            level_raw_accum: List[str] = []

            for base_path in partial_paths:
                options = self.taxonomy.children_of(base_path)

                options_exp = {_: ','.join(self.taxonomy.children_of(base_path + [_])) for _ in options}

                if not options:
                    continue  #

                prompt = self.prompt_builder.build_level_prompt(
                    title=question[0],  # 假设 question 是 (title, abstract) 元组
                    abstract=question[1],
                    level_index=level_idx,
                    parent_path=base_path,
                    options=options,
                    options_exp=options_exp,
                    max_choices=self.cfg.max_choices_per_level + level_idx
                )

                validator = ChoiceValidator(options, max_k=self.cfg.max_choices_per_level + 1 + level_idx)
                choices: List[str] = []
                last_raw = ""
                for attempt in range(self.cfg.max_retries + 1):
                    raw = self.llm.invoke_text(prompt)
                    last_raw = raw
                    items = self.llm.parse_bracket_list(
                        raw,
                        strict_list_regex=self.cfg.strict_list_regex,
                        bracket_inner_regex=self.cfg.bracket_inner_regex,
                        term_max_len=self.cfg.term_max_len,
                    )
                    valid_items = validator.validate_many(items)
                    if valid_items:
                        choices = valid_items
                        break


                level_raw_accum.append(last_raw)
                if not choices:

                    continue


                for ch in choices:
                    next_partial_paths.append(base_path + [ch])

            raws.append("\n".join(level_raw_accum))
            partial_paths = next_partial_paths
            if not partial_paths:
                return ClassificationResult(paths=[], raw_outputs=raws, valid=False)

        return ClassificationResult(paths=partial_paths, raw_outputs=raws, valid=len(partial_paths) > 0)