from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# State holds our own dataclasses (Issue, FixProposal, and -- for the
# content-generation pipeline in agent/generation.py --
# GenerationRequest, which stays in GenerationState for the whole run
# and therefore gets checkpointed too), none of which are JSON-native.
# The default serializer will pickle-fallback and warn that unregistered
# types will be rejected in a future langgraph version -- explicitly
# allowlisting them here is the fix, not a workaround to silence the
# warning. Extracted to its own module (rather than living inline in
# main.py) so tests can build a checkpointer exactly the same way
# production does, instead of a parallel copy that could drift. Shared
# by both build_graph() (agent/graph.py) and build_generation_graph()
# (agent/generation.py) -- one serializer, one allowlist, not a
# duplicated copy per pipeline.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        ("aem_adapter.base", "Issue"),
        ("agent.fixes", "FixProposal"),
        ("agent.generation", "GenerationRequest"),
    ]
)


def make_checkpointer(conn) -> SqliteSaver:
    """
    Builds a ready-to-use SqliteSaver on the given sqlite3 connection
    (a real file, or ":memory:" for tests) with the correct serializer
    already wired in and schema already set up.
    """
    checkpointer = SqliteSaver(conn, serde=SERDE)
    checkpointer.setup()
    return checkpointer
