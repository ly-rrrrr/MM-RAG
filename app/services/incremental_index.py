from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class ParentHashDiffPlan:
    """父块 Hash 差异计划。

    这是增量索引的纯计算部分：对比旧 parent_hash 与新 parent_hash，
    判断哪些父块可复用、哪些旧父块应删除、哪些新父块应写入。
    使用 Counter 保留重复 Hash 的数量，避免 set diff 误判重复内容。
    """

    reused_hashes: List[str]
    removed_hashes: List[str]
    added_hashes: List[str]

    @property
    def has_changes(self) -> bool:
        return bool(self.removed_hashes or self.added_hashes)


def plan_parent_hash_diff(old_hashes: Iterable[str], new_hashes: Iterable[str]) -> ParentHashDiffPlan:
    """根据父块 Hash 生成局部更新计划。"""
    old_counter = Counter(h for h in old_hashes if h)
    new_counter = Counter(h for h in new_hashes if h)

    all_hashes = sorted(set(old_counter) | set(new_counter))
    reused: List[str] = []
    removed: List[str] = []
    added: List[str] = []

    for chunk_hash in all_hashes:
        old_count = old_counter.get(chunk_hash, 0)
        new_count = new_counter.get(chunk_hash, 0)
        reused.extend([chunk_hash] * min(old_count, new_count))
        if old_count > new_count:
            removed.extend([chunk_hash] * (old_count - new_count))
        elif new_count > old_count:
            added.extend([chunk_hash] * (new_count - old_count))

    return ParentHashDiffPlan(
        reused_hashes=reused,
        removed_hashes=removed,
        added_hashes=added,
    )
