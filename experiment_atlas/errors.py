"""오류 형식.

모든 오류는 ``message``(무슨 일이 있었는지)와 ``hint``(어떻게 고치는지)를 가진다.
화면은 이 둘을 그대로 보여 준다. 사용자에게 보이는 문구는 영어로 쓴다.
"""

from __future__ import annotations


class AtlasError(Exception):
    """Experiment Atlas가 설명할 수 있는 오류의 공통 부모."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint
