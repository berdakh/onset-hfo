"""Ask about the case: a window for a meeting's screen.

One line to type a question into and the answer under it, in type large
enough to read from the back of a room (`onset_review.caseassistant` does the
answering and the checking). What the window adds is what a room needs to
see: an answer that failed its checks is shown as *not answered*, with the
reason, in place of the answer and never beside it; the files an answer
rests on are listed under it; and the line above the question says which
model is answering, or that none is and the analyses are being quoted.

The question runs off the window's thread and can be stopped. Nothing asked
here is written to the case.
"""

from __future__ import annotations

from qtpy.QtCore import Qt, QThread, Signal
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from onset_review import theme

__all__ = ["AskDialog"]


class _Asking(QThread):
    answered = Signal(object)

    def __init__(self, assistant, question: str, history, parent=None):
        super().__init__(parent)
        self.assistant, self.question, self.history = assistant, question, list(history)
        self._stop = False

    def stop(self) -> None:
        self._stop = True
        self.assistant.backend.abort()

    def run(self) -> None:
        try:
            answer = self.assistant.ask(self.question, should_stop=lambda: self._stop,
                                        history=self.history)
        except Exception as error:      # noqa: BLE001 - shown in the window, not raised
            from onset_review.caseassistant import CaseAnswer

            answer = CaseAnswer(self.question, refused=True,
                                reason=f"{type(error).__name__}: {error}",
                                text="The model could not be reached or failed: "
                                     f"{type(error).__name__}: {error}")
        self.answered.emit(answer)


class AskDialog(QDialog):
    """A question line, the checked answer, and what it rests on."""

    def __init__(self, case, backend=None, parent=None):
        super().__init__(parent)
        from onset_review.caseassistant import CaseAssistant, backend_for

        self.assistant = CaseAssistant(case, backend if backend is not None else backend_for())
        self.history: list[tuple[str, str]] = []
        self.last = None
        self._job: _Asking | None = None
        self.setWindowTitle(f"Ask about case {case.case_id}")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1000, 560)
        tokens = theme.current()
        self.model = QLabel(f"Answering with: {self.assistant.backend.describe()}. Every "
                            "answer is checked against the case's results before it is shown.")
        self.model.setObjectName("onset_ask_model")
        self.model.setStyleSheet(f"color:{tokens.text_muted};font-size:{theme.pt(9)}pt;")
        self.model.setWordWrap(True)
        self.question = QLineEdit()
        self.question.setObjectName("onset_ask_question")
        self.question.setPlaceholderText("Ask about the recordings, the analyses, how the "
                                         "findings hold up, or what is still waiting")
        self.question.setStyleSheet(f"font-size:{theme.pt(13)}pt;padding:6px;")
        self.question.returnPressed.connect(self.ask)
        self.ask_button = QPushButton("Ask")
        self.ask_button.clicked.connect(lambda _=False: self.ask())
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(lambda _=False: self.stop())
        self.state = QLabel("")
        self.state.setObjectName("onset_ask_state")
        self.state.setStyleSheet(f"font-size:{theme.pt(11)}pt;font-weight:600;")
        self.answer = QLabel("")
        self.answer.setObjectName("onset_ask_answer")
        self.answer.setWordWrap(True)
        self.answer.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.answer.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.answer.setStyleSheet(f"font-size:{theme.pt(16)}pt;color:{tokens.text};")
        self.sources = QLabel("")
        self.sources.setObjectName("onset_ask_sources")
        self.sources.setWordWrap(True)
        self.sources.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.sources.setStyleSheet(f"color:{tokens.text_muted};font-size:{theme.pt(9)}pt;")
        row = QHBoxLayout()
        row.addWidget(self.question, 1)
        row.addWidget(self.ask_button)
        row.addWidget(self.stop_button)
        box = QVBoxLayout(self)
        box.addWidget(self.model)
        box.addLayout(row)
        box.addWidget(self.state)
        box.addWidget(self.answer, 1)
        box.addWidget(self.sources)

    def ask(self, question: str | None = None, wait: bool = False):
        """Ask the typed question (or `question`). `wait` answers before
        returning, for tests and scripts."""
        text = (question if question is not None else self.question.text()).strip()
        if not text or self._job is not None:
            return None
        self.question.setText(text)
        self.state.setText("Looking it up…")
        self.answer.setText("")
        self.sources.setText("")
        self.ask_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._job = _Asking(self.assistant, text, self.history, self)
        self._job.answered.connect(self._show)
        if wait:
            self._job.run()
            return self.last
        self._job.start()
        return None

    def stop(self) -> None:
        if self._job is not None:
            self._job.stop()

    def _show(self, answer) -> None:
        tokens = theme.current()
        self.last = answer
        job, self._job = self._job, None
        if job is not None and job.isRunning():
            job.wait(2000)
        self.ask_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if answer.refused:
            # In place of an answer, never beside one.
            self.state.setText("Not answered")
            self.state.setStyleSheet(f"font-size:{theme.pt(11)}pt;font-weight:600;"
                                     f"color:{tokens.bad};")
            self.answer.setText(answer.text)
            self.sources.setText(f"Why: {answer.reason}" if answer.reason != answer.text
                                 else "")
            return
        self.state.setText("Checked against the case's results")
        self.state.setStyleSheet(f"font-size:{theme.pt(11)}pt;font-weight:600;"
                                 f"color:{tokens.text};")
        self.answer.setText(answer.text)
        self.sources.setText("From: " + "; ".join(answer.sources) if answer.sources else "")
        self.history.append((answer.question, answer.text))

    def closeEvent(self, event):      # noqa: N802  (Qt's spelling)
        self.stop()
        if self._job is not None and self._job.isRunning():
            self._job.wait(3000)
        super().closeEvent(event)
