"""Compatibility entry point for the ReAct discovery node.

The project originally used `agents.py`. `integrate.py` imports this file so
the pipeline can refer to the discovery step as `agent.py`.
"""

from agents import (  # noqa: F401
    DEFAULT_MASTER_QUERY,
    DiscoveryOutput,
    ValidLink,
    create_impact_weaver_agent,
    run_react_discovery,
)


if __name__ == "__main__":
    run_react_discovery()
