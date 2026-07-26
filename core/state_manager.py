from PIL import Image
from typing import Optional


class StateManager:
    def __init__(self, max_history: int = 50):
        self.max_history = max_history
        self._undo_stack: list[Image.Image] = []
        self._redo_stack: list[Image.Image] = []
        self._current: Optional[Image.Image] = None

    @property
    def current(self) -> Optional[Image.Image]:
        return self._current

    @current.setter
    def current(self, img: Image.Image):
        self._current = img

    def push(self, img: Image.Image):
        if self._current is not None:
            self._undo_stack.append(self._current.copy())
            if len(self._undo_stack) > self.max_history:
                self._undo_stack.pop(0)
        self._current = img.copy()
        self._redo_stack.clear()

    def undo(self) -> Optional[Image.Image]:
        if not self._undo_stack:
            return None
        if self._current is not None:
            self._redo_stack.append(self._current.copy())
        self._current = self._undo_stack.pop()
        return self._current

    def redo(self) -> Optional[Image.Image]:
        if not self._redo_stack:
            return None
        if self._current is not None:
            self._undo_stack.append(self._current.copy())
        self._current = self._redo_stack.pop()
        return self._current

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def reset(self):
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._current = None

    def history_size(self) -> dict:
        return {
            'undo': len(self._undo_stack),
            'redo': len(self._redo_stack),
        }
