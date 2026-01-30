import json
from typing import Dict, List
from .types import TaxonNode

class Taxonomy:
    """
    A generic N-level taxonomy.
    
    Input JSON format (example from MSC-like file):
    {
      "L1 name A": {
          "L2 name a1": ["L3 leaf a1-1", "L3 leaf a1-2", ...],
          "L2 name a2": ["L3 leaf a2-1", ...]
      },
      "L1 name B": { ... }
    }
    
    This loader also supports deeper trees if values are nested dicts instead of lists.
    """
    def __init__(self, root: Dict[str, TaxonNode]):
        self.root = root

    @staticmethod
    def _to_node(obj) -> TaxonNode:
        # Not used directly; construction happens via _build_tree
        raise NotImplementedError

    @classmethod
    def from_json_file(cls, path: str) -> "Taxonomy":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        root: Dict[str, TaxonNode] = {}
        for l1_name, l2_obj in data.items():
            root[l1_name] = cls._build_tree(l1_name, l2_obj)
        return cls(root)

    @classmethod
    def _build_tree(cls, name: str, obj) -> TaxonNode:
        node = TaxonNode(name=name)
        # If obj is a list -> leaf-level list of strings
        if isinstance(obj, list):
            # children as terminal leaves (no deeper levels)
            for leaf_name in obj:
                node.children[leaf_name] = TaxonNode(name=leaf_name)
            return node
        # If obj is a dict -> deeper levels
        if isinstance(obj, dict):
            for child_name, child_obj in obj.items():
                node.children[child_name] = cls._build_tree(child_name, child_obj)
            return node
        # Otherwise, treat as leaf (string)
        return node

    # -------- navigation helpers --------
    def level1_options(self) -> List[str]:
        return list(self.root.keys())

    def children_of(self, path: List[str]) -> List[str]:
        """Return child names of the node at given path.
        path: [L1, L2, ..., Lk]
        """
        if not path:
            return self.level1_options()
        node = self._find_node(path)
        return node.child_names() if node else []

    def _find_node(self, path: List[str]) -> TaxonNode:
        if not path:
            # virtual root
            return TaxonNode(name="__ROOT__", children=self.root)
        cur_children = self.root
        cur_node = None
        for name in path:
            cur_node = cur_children.get(name)
            if cur_node is None:
                return None
            cur_children = cur_node.children
        return cur_node

    def is_valid_choice(self, path: List[str], choice: str) -> bool:
        return choice in set(self.children_of(path))

    def depth(self) -> int:
        # Approximate max depth by DFS
        def _depth(node: TaxonNode) -> int:
            if node.is_leaf:
                return 1
            return 1 + max((_depth(c) for c in node.children.values()), default=0)
        return max((_depth(n) for n in self.root.values()), default=0)