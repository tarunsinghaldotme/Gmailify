"""Agent dispatcher for parallel execution."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AgentDispatcher:
    """Runs agent calls, optionally in parallel via ThreadPoolExecutor."""

    def __init__(self, max_workers: int = 3):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def run_single(self, agent_fn: Callable, *args: Any) -> Any:
        """Run a single agent synchronously. Returns the agent result."""
        return agent_fn(*args)

    def run_parallel(self, tasks: list[tuple[Callable, tuple]]) -> list[Any]:
        """Run multiple agents in parallel. Returns list of results in order.

        Args:
            tasks: List of (callable, args_tuple) pairs.

        Returns:
            List of results in the same order as input tasks.
        """
        futures: list[Future] = []
        for fn, args in tasks:
            futures.append(self._executor.submit(fn, *args))

        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as e:
                logger.error("Parallel agent task failed: %s", e)
                from gmail_agent.models import AgentResult
                results.append(AgentResult(
                    text=f"Agent error: {str(e)}",
                    success=False,
                ))
        return results

    def shutdown(self) -> None:
        """Shutdown the thread pool."""
        self._executor.shutdown(wait=False)
