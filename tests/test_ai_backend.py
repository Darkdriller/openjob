"""M14 + M15: AI backend abstraction and prompt templates."""

from __future__ import annotations

import json

import pytest

from job_agent.ai.backend import StubBackend, generate_json
from job_agent.prompts.templates import (
    cover_letter_prompt,
    job_extraction_prompt,
    resume_tailor_prompt,
    visa_review_prompt,
)


def test_stub_backend_returns_no_op_json():
    b = StubBackend()
    out = b.complete("sys", "usr", want_json=True)
    obj = json.loads(out)
    assert obj["no_op"] is True


def test_generate_json_validates_schema():
    b = StubBackend()
    schema = {
        "type": "object",
        "required": ["no_op"],
        "properties": {"no_op": {"type": "boolean"}, "reason": {"type": "string"}},
        "additionalProperties": True,
    }
    res = generate_json(b, system="s", user="u", schema=schema)
    assert res.ok, res.error


def test_generate_json_rejects_bad_schema():
    b = StubBackend()
    # The stub returns a permissive multi-shape payload, so to force a
    # rejection require something it does NOT supply.
    schema = {
        "type": "object",
        "required": ["only_appears_in_real_ai_responses"],
    }
    res = generate_json(b, system="s", user="u", schema=schema)
    assert not res.ok


def test_resume_tailor_prompt_shape():
    sys_p, user_p, schema = resume_tailor_prompt(
        job_title="SWE Intern", company="Acme",
        jd="we want python and react",
        bullets=[{"text": "Built X with Python.", "allowed": [], "fact_ids": ["x"]}],
        facts_summary="...",
    )
    assert "no_op" in schema["required"]
    assert "preserve" in sys_p.lower()
    assert "Acme" in user_p


def test_cover_letter_prompt_schema_has_paragraphs():
    sys_p, user_p, schema = cover_letter_prompt(
        job_title="DE Intern", company="Foo",
        jd="...", identity={"name": "X"}, facts_summary="...",
    )
    assert "paragraphs" in schema["properties"]
    assert schema["properties"]["paragraphs"]["maxItems"] == 5


def test_job_extraction_schema_has_remote_policy_enum():
    sys_p, user_p, schema = job_extraction_prompt(page_text="...", url="https://x")
    assert schema["properties"]["remote_policy"]["enum"] == [
        "onsite", "hybrid", "remote", "unknown",
    ]


def test_visa_review_schema_enum():
    sys_p, user_p, schema = visa_review_prompt(jd="...", user_visa={"status": "student"})
    assert schema["properties"]["status"]["enum"] == ["pass", "review", "reject", "unknown"]
