"""Shared vocabulary for the RAG pipeline: metadata keys, tasks, safety.

Pure data - no imports beyond the standard library - so every other module
can depend on it without cycles.
"""

SECTION_TYPE_KEY = "section_type"
SECTION_BODY_CONTENT = "body_content"
SECTION_TAIL_REFERENCE = "tail_reference"

# Medical-genre section taxonomy (assigned during ingestion)
SECTION_ABSTRACT = "abstract"
SECTION_METHODS = "methods"
SECTION_RESULTS = "results"
SECTION_DIAGNOSIS = "diagnosis"
SECTION_TREATMENT_DOSAGE = "treatment_dosage"
SECTION_LAB_RESULTS = "lab_results"
SECTION_DISCLAIMER = "disclaimer"

CHUNK_TYPE_KEY = "chunk_type"
CHUNK_TYPE_TEXT = "text"
CHUNK_TYPE_TABLE = "table"

# Per-user document isolation: every point carries an owner_id; points tagged
# with SHARED_OWNER_ID form the shared corpus visible to everyone (e.g.
# batch-indexed reference material). When a requester identity is provided,
# retrieval always filters on owner IN {requester, shared}, so the
# authorization boundary sits before search - never in prompts.
OWNER_ID_KEY = "owner_id"
SHARED_OWNER_ID = "shared"

# Per-thread document isolation: every point carries a thread_id so each chat
# only retrieves documents uploaded in that specific chat session. Points with
# thread_id=None are visible to all threads (backward compat / shared corpus).
THREAD_ID_KEY = "thread_id"
HAS_THREAD_ID_KEY = "has_thread_id"

# Soft-delete flag stamped on a document's points. Points tagged deleted=True
# are excluded from every retrieval path but keep their vectors so a restore
# brings the document back without re-embedding.
DELETED_KEY = "deleted"

# Query tasks resolved by the router (Layer 1)
TASK_QA = "qa"
TASK_SUMMARIZE = "summarize"
TASK_EXTRACT = "extract"
TASK_COMPARE = "compare"
TASK_CHITCHAT = "chitchat"
KNOWN_TASKS = (TASK_QA, TASK_SUMMARIZE, TASK_EXTRACT, TASK_COMPARE, TASK_CHITCHAT)

SAFETY_NORMAL = "normal"
SAFETY_DOSAGE = "dosage_advice"
SAFETY_EMERGENCY = "emergency"

EMERGENCY_MESSAGE = (
    "**This sounds like it may be a medical emergency.**\n\n"
    "I'm a document assistant and cannot help with urgent clinical situations.\n"
    "- **Call your local emergency number (e.g., 911) immediately**, or\n"
    "- **Go to the nearest emergency department** right away.\n\n"
    "Do not wait for an online answer for symptoms such as chest pain, severe "
    "breathing difficulty, signs of stroke, heavy bleeding, loss of "
    "consciousness, or suspected overdose."
)

DOSAGE_CAUTION_BLOCK = (
    "The user is asking about medication dosage or changes to a treatment plan. "
    "You may report what the provided documents state about dosages, but you must: "
    "(1) never present information as personalized medical advice, "
    "(2) explicitly advise consulting the prescribing physician or pharmacist before "
    "starting, stopping, or changing any medication, and "
    "(3) preserve all units and values exactly as written in the documents."
)

DEFAULT_DISCLAIMER_TEXT = (
    "_This answer is generated from your uploaded documents and is for informational "
    "purposes only. It is not medical advice, diagnosis, or treatment. Always consult "
    "a qualified healthcare professional._"
)
