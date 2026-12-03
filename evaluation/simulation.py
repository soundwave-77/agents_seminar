"""Keep a failed DeepEval scenario from cancelling the rest of the batch."""

import logging
from collections.abc import Callable

from deepeval.simulator import ConversationSimulator

logger = logging.getLogger(__name__)


class IsolatedConversationSimulator(ConversationSimulator):
    def __init__(self, *, on_error: Callable[[int, Exception], None], **kwargs):
        super().__init__(**kwargs)
        self.on_error = on_error

    async def _a_simulate_single_conversation(self, *, index, **kwargs):
        # DeepEval's batch uses gather without return_exceptions. Isolate at the
        # scenario boundary so user generation, author and controller failures
        # all stop only this scenario. Cancellation must still propagate.
        try:
            return await super()._a_simulate_single_conversation(index=index, **kwargs)
        except Exception as error:
            logger.exception("Dialogue scenario %s failed", index)
            self.on_error(index, error)
            return None

    def simulate(self, *args, **kwargs):
        results = super().simulate(*args, **kwargs)
        self.simulated_conversations = [
            result for result in results if result is not None
        ]
        return self.simulated_conversations
