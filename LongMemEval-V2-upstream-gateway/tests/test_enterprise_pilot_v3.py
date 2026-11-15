"""The prompt-only revision must retain v2's protocol and transport contracts."""
from __future__ import annotations

from unittest.mock import patch

import run_enterprise_evidence_pilot_v2 as wrapper_v2
import run_enterprise_evidence_pilot_v3 as wrapper_v3
from memory_modules import enterprise_evidence_pilot_v2 as protocol_v2
from memory_modules import enterprise_evidence_pilot_v3 as protocol_v3
from tests import test_enterprise_evidence_pilot_v2 as protocols
from tests import test_enterprise_pilot_runner_v2 as runners
from tests.test_enterprise_evidence_pilot import fixture


class EnterpriseV3ProtocolTest(protocols.EnterpriseV2ProtocolTest):
    def setUp(self):
        patcher = patch.object(protocols, "pilot", protocol_v3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_instruction_and_identity_change_between_versions(self):
        source = fixture(images=True)
        v2 = protocol_v2.prepare_job(*source)
        v3 = protocol_v3.prepare_job(*source)
        self.assertIs(protocol_v3.validate_assessment, protocol_v2.validate_assessment)
        self.assertIs(protocol_v3.parse_assessment, protocol_v2.parse_assessment)
        self.assertNotEqual(v2["input_sha256"], v3["input_sha256"])
        self.assertNotEqual(v2["messages"][0], v3["messages"][0])
        for key in ("catalog", "reference_index", "image_refs", "candidate_final", "question", "skip_status"):
            self.assertEqual(v2[key], v3[key])
        self.assertEqual(v2["messages"][1:], v3["messages"][1:])


class EnterpriseV3PacketTest(protocols.EnterpriseV2PacketTest):
    def setUp(self):
        patcher = patch.object(protocols, "pilot", protocol_v3)
        patcher.start()
        self.addCleanup(patcher.stop)


class EnterpriseV3RunnerTest(runners.EnterprisePilotV2IntegrationTest):
    def setUp(self):
        for name, value in (("runner", wrapper_v3.engine), ("wrapper", wrapper_v3)):
            patcher = patch.object(runners, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        super().setUp()

    def test_v3_has_independent_v2_namespace_and_includes_own_code_hashes(self):
        self.assertIsNot(wrapper_v2.engine, wrapper_v3.engine)
        self.assertIs(wrapper_v2.engine.protocol, protocol_v2)
        self.assertIs(wrapper_v3.engine.protocol, protocol_v3)
        self.assertNotEqual(wrapper_v2.OUTPUT_NAME, wrapper_v3.OUTPUT_NAME)
        expected = {"run_enterprise_evidence_pilot_v3.py", "memory_modules/enterprise_evidence_pilot_v3.py"}
        self.assertTrue(expected.issubset(wrapper_v3.engine.METHOD_FILES))


if __name__ == "__main__":
    import unittest
    unittest.main()
