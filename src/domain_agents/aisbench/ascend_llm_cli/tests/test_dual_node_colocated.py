"""Dual-node colocated (multi-node mixed TP) plan, topology and validation."""

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from deploy_eval_v2.compiler import compiled_deployment
from deploy_eval_v2.deploy import execute_deployment
from deploy_eval_v2.deployment_compiler import compile_bound_deployment
from deploy_eval_v2.deployment_model import validate_deploy_plan
from deploy_eval_v2.protocol import ProtocolError
from deploy_eval_v2.remote_guard import HostGuard
from deploy_eval_v2.top_input import validate as validate_top_input
from deploy_eval_v2.topology import placement_entries


def dual_plan():
    return {
        "schema_version": "1.0",
        "task_id": "dual",
        "intent": "deploy",
        "deployment": {
            "id": "dual",
            "topology": "colocated",
            "model": {"id": "model", "served_name": "qwen"},
            "runtime": {"mode": "existing_container"},
            "instances": [{
                "id": "mixed",
                "role": "mixed",
                "placement": {"nodes": [
                    {"node": "n1", "devices": [0, 1]},
                    {"node": "n2", "devices": [0, 1]},
                ]},
                "launch": {
                    "program": "vllm serve",
                    "preserve_reference": True,
                    "args": {"tensor-parallel-size": 4, "max-model-len": 8192},
                    "env": {"HCCL_IF_BASE_PORT": "64023"},
                },
                "ports": {"http": 1, "hccl": 1, "master": 1},
                "checks": {"health": "/v1/models",
                           "prefix_cache_reset": "/reset_prefix_cache",
                           "metrics": "/metrics"},
            }],
            "connections": {},
            "endpoint": {"instance": "mixed", "port": "http"},
        },
        "policy": {"idle_timeout_seconds": 900, "on_idle": "keep_service",
                   "on_failure": "release_owned"},
        "execution": {"startup_timeout_seconds": 900, "smoke_timeout_seconds": 30,
                      "dependency_timeout_seconds": 120,
                      "proxy_start_after_models_healthy": True,
                      "enable_cache_reset_api": False, "max_retries": 0},
        "unresolved": [],
    }


def dual_bindings():
    def node(host, ip, interface, machine, container, python, ports):
        return {
            "host": host,
            "work_dir": "/work",
            "model_paths": {"model": "/weights"},
            "guard_root": "/guard",
            "container": container,
            "container_work_root": "/work",
            "python": python,
            "serving_python": "/opt/aisbench-env/bin/python",
            "machine_id": machine,
            "deployments": {"dual": {
                "network": {"ip": ip, "interface": interface},
                "ports": {"mixed": ports},
            }},
        }
    return {
        "schema_version": "1.0",
        "task_id": "dual",
        "nodes": {
            "n1": node("control.example", "192.0.2.1", "eth0", "1" * 32,
                       {"self": True, "id": "a" * 64},
                       "/opt/msagent/.venv/bin/python",
                       {"http": 18092, "hccl": 64023, "master": 29501}),
            "n2": node("peer.example", "192.0.2.2", "eth1", "2" * 32,
                       {"id": "b" * 64, "image": "sha256:" + "c" * 64},
                       "/opt/aisbench-env/bin/python",
                       {"http": 18093, "hccl": 64023, "master": 29501}),
        },
    }


class MultiNodePlacementModelTest(unittest.TestCase):
    def test_schema_accepts_multi_node_placement(self):
        validate_deploy_plan(dual_plan())

    def test_schema_rejects_single_node_nodes_list(self):
        plan = dual_plan()
        plan["deployment"]["instances"][0]["placement"]["nodes"] = [
            {"node": "n1", "devices": [0]}]
        with self.assertRaises(ProtocolError):
            validate_deploy_plan(plan)

    def test_placement_entries_ranks_follow_order(self):
        entries = placement_entries(dual_plan()["deployment"]["instances"][0])
        self.assertEqual([entry["node"] for entry in entries], ["n1", "n2"])
        legacy = {"placement": {"node": "n1", "devices": [0]}}
        self.assertEqual(placement_entries(legacy), [{"node": "n1", "devices": [0]}])


class MultiNodeCompileTest(unittest.TestCase):
    def test_compiles_two_groups_with_native_mp_flags(self):
        compiled = compile_bound_deployment(dual_plan(), dual_bindings())
        self.assertEqual(list(compiled["groups"]), ["n1/model", "n2/model"])
        self.assertEqual(compiled["endpoint"], "http://192.0.2.1:18092")
        self.assertEqual(compiled["endpoint_group"], "n1/model")
        leader = compiled["groups"]["n1/model"]
        peer = compiled["groups"]["n2/model"]
        self.assertEqual(leader["health_urls"], ["http://192.0.2.1:18092/v1/models"])
        self.assertEqual(peer["health_urls"], [])
        self.assertEqual(leader["npu_ids"], [0, 1])
        self.assertEqual(peer["npu_ids"], [0, 1])
        a1 = leader["commands"][0]["argv"]
        a2 = peer["commands"][0]["argv"]
        for argv, rank, port in ((a1, "0", "18092"), (a2, "1", "18093")):
            self.assertEqual(argv[argv.index("--nnodes") + 1], "2")
            self.assertEqual(argv[argv.index("--node-rank") + 1], rank)
            self.assertEqual(argv[argv.index("--master-addr") + 1], "192.0.2.1")
            self.assertEqual(argv[argv.index("--master-port") + 1], "29501")
            self.assertEqual(argv[argv.index("--distributed-executor-backend") + 1], "mp")
            self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "4")
            self.assertEqual(argv[argv.index("--host") + 1], "0.0.0.0")
            self.assertEqual(argv[argv.index("--port") + 1], port)
        self.assertNotIn("--headless", a1)
        self.assertIn("--headless", a2)
        self.assertEqual(leader["commands"][0]["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(leader["commands"][0]["env"]["HCCL_IF_IP"], "192.0.2.1")
        self.assertEqual(peer["commands"][0]["env"]["HCCL_IF_IP"], "192.0.2.2")
        self.assertEqual(peer["commands"][0]["env"]["GLOO_SOCKET_IFNAME"], "eth1")
        self.assertEqual(leader["commands"][0]["env"]["HCCL_IF_BASE_PORT"], "64023")
        self.assertEqual(compiled["metrics_urls"], ["http://192.0.2.1:18092/metrics"])
        self.assertEqual(compiled["reset_urls"],
                         ["http://192.0.2.1:18092/reset_prefix_cache"])
        self.assertEqual(compiled["metric_instances"][0]["node"], "n1")
        self.assertEqual(compiled["prefill_url"], "http://192.0.2.1:18092")
        scripts = compiled_deployment(dual_plan(), dual_bindings())["scripts"]
        for group in ("n1/model", "n2/model"):
            self.assertEqual({item["purpose"] for item in scripts[group]},
                             {"service", "dependency"})

    def test_device_map_applies_per_node(self):
        bindings = dual_bindings()
        bindings["nodes"]["n1"]["container"]["device_id_map"] = {"6": 0, "7": 1}
        bindings["nodes"]["n2"]["container"]["device_id_map"] = {"6": 0, "7": 1}
        plan = dual_plan()
        for entry in plan["deployment"]["instances"][0]["placement"]["nodes"]:
            entry["devices"] = [6, 7]
        compiled = compile_bound_deployment(plan, bindings)
        for group in compiled["groups"].values():
            self.assertEqual(group["commands"][0]["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0,1")
            self.assertEqual(group["device_map"]["basis"], "declared")

    def test_multi_node_rejects_explicit_selection_and_unequal_devices(self):
        for mutation in ("selection", "width", "role", "dp", "headless"):
            plan = dual_plan()
            instance = plan["deployment"]["instances"][0]
            if mutation == "selection":
                instance["launch"]["env"]["ASCEND_RT_VISIBLE_DEVICES"] = "0,1"
            elif mutation == "width":
                instance["placement"]["nodes"][1]["devices"] = [0]
                instance["launch"]["args"]["tensor-parallel-size"] = 3
            elif mutation == "role":
                instance["role"] = "prefill"
            elif mutation == "headless":
                instance["launch"]["args"]["headless"] = True
            else:
                instance["launch"]["args"]["data-parallel-size"] = 2
                instance["launch"]["args"]["tensor-parallel-size"] = 2
            with self.assertRaises(ProtocolError):
                compile_bound_deployment(plan, dual_bindings())

    def test_multi_node_requires_master_port(self):
        bindings = dual_bindings()
        for node in bindings["nodes"].values():
            node["deployments"]["dual"]["ports"]["mixed"].pop("master")
        with self.assertRaises(ProtocolError):
            compile_bound_deployment(dual_plan(), bindings)

    def test_peer_group_does_not_expose_endpoint_or_health(self):
        compiled = compile_bound_deployment(dual_plan(), dual_bindings())
        peer = compiled["groups"]["n2/model"]
        self.assertEqual(peer["model_health_urls"], [])
        self.assertNotIn(compiled["endpoint"], peer["health_urls"])


class TopInputDualHostColocatedTest(unittest.TestCase):
    EXAMPLE = (Path(__file__).resolve().parents[2] / "skills" / "ascend-llm-router"
               / "references" / "examples" / "colocated-existing-deploy-eval-perf.json")

    def data(self):
        value = json.loads(self.EXAMPLE.read_text(encoding="utf-8"))
        value["nodes"]["n2"] = {
            "host": "node-02.example",
            "allowed_root": "/srv/work2",
            "guard_root": "/srv/guard2",
            "model_paths": {"qwen3-8b": "/models/Qwen3-8B"},
            "network": {"ip": "192.0.2.12", "interface": "eth1"},
            "container": {
                "id": "b" * 64,
                "image": "sha256:" + "c" * 64,
            },
            "container_work_root": "/srv/containers/work2",
            "authorization": {"preempt_other_processes": False, "create_work_root": True},
        }
        instance = value["deployment"]["instances"][0]
        instance.pop("node")
        instance.pop("devices")
        instance["nodes"] = [
            {"node": "n1", "devices": [6]},
            {"node": "n2", "devices": [6]},
        ]
        instance["ports"] = {"http": 8020, "master": 29501}
        return value

    def codes(self, mutate):
        value = self.data()
        mutate(value)
        return {issue["code"] for issue in validate_top_input(value)["issues"]}

    def test_valid_scenario_is_dual_host(self):
        report = validate_top_input(self.data())
        self.assertTrue(report["valid"], report["issues"])
        self.assertEqual(report["scenario"],
                         "colocated-dual-host-existing-deploy-eval-perf")

    def test_missing_master_port_is_rejected(self):
        codes = self.codes(lambda value: value["deployment"]["instances"][0]["ports"].pop("master"))
        self.assertIn("INSTANCE_PORTS", codes)

    def test_duplicate_nodes_and_unequal_devices_rejected(self):
        def duplicate(value):
            value["deployment"]["instances"][0]["nodes"][1]["node"] = "n1"
        self.assertIn("INSTANCE_NODE", self.codes(duplicate))

        def unequal(value):
            value["deployment"]["instances"][0]["nodes"][1]["devices"] = [6, 7]
        self.assertIn("INSTANCE_DEVICES", self.codes(unequal))

    def test_generated_multi_node_args_are_rejected(self):
        for args in ({"nnodes": 2}, {"headless": True}):
            def mutate(value, args=args):
                value["deployment"]["instances"][0]["args"] = dict(args)
            self.assertIn("INSTANCE_ARGS", self.codes(mutate))

    def test_non_mixed_multi_node_is_rejected(self):
        def mutate(value):
            value["deployment"]["instances"][0]["role"] = "prefill"
        self.assertIn("INSTANCE_ROLE", self.codes(mutate))

    def test_all_declared_nodes_must_participate(self):
        value = self.data()
        value["nodes"]["n3"] = copy.deepcopy(value["nodes"]["n2"])
        value["nodes"]["n3"]["host"] = "node-03.example"
        value["nodes"]["n3"]["network"]["ip"] = "192.0.2.13"
        value["nodes"]["n3"]["container"]["id"] = "d" * 64
        issues = validate_top_input(value)["issues"]
        self.assertIn("NODE_UNUSED", {issue["code"] for issue in issues})

    def test_model_sync_is_checked_for_dual_host_colocated(self):
        value = self.data()
        value["deployment"]["model_sync"] = {"mode": "auto"}
        report = validate_top_input(value)
        self.assertTrue(report["valid"], report["issues"])
        value["deployment"]["model_sync"] = {"mode": "banana"}
        codes = {issue["code"] for issue in validate_top_input(value)["issues"]}
        self.assertIn("MODEL_SYNC_MODE", codes)
        value["deployment"]["model_sync"] = {"mode": "auto"}
        value["nodes"]["n2"]["model_paths"].pop("qwen3-8b")
        codes = {issue["code"] for issue in validate_top_input(value)["issues"]}
        self.assertIn("MODEL_SYNC_MODEL_PATH", codes)


class DualNodeDeployTests(unittest.TestCase):
    """Lock cross-node start ordering, leader-only health and per-node cleanup."""

    def deploy(self, folder, fail=None):
        topology = compile_bound_deployment(dual_plan(), dual_bindings())
        scripts = {key: [{"instance": "mixed", "purpose": "service"},
                         {"instance": "mixed", "purpose": "dependency"}]
                   for key in topology["groups"]}
        compiled = {"topology": topology, "scripts": scripts}
        calls, nodes = [], {}
        for index, name in enumerate(("n1", "n2")):
            node = Mock()
            node.guard = HostGuard(Path(folder) / name, name, "a" * 64)
            node.runner = Mock(side_effect=lambda argv, **kw: (1 if argv[0] == "fuser" else 0, b"", b""))
            for method in ("install_scripts", "start_container", "check_dependency", "start_service"):
                def action(*args, tag=name + "." + method, **kw):
                    calls.append(tag)
                    if tag == fail:
                        raise ProtocolError("UNKNOWN_OUTCOME")
                    return {}
                getattr(node, method).side_effect = action
            def create(*args, tag=name + ".create", cid=str(index + 1) * 64):
                calls.append(tag)
                return {"container_id": cid}
            node.create.side_effect = create
            nodes[name] = node
        execution = {"startup_timeout_seconds": 30, "dependency_timeout_seconds": 10,
                     "smoke_timeout_seconds": 5, "proxy_start_after_models_healthy": True,
                     "max_retries": 0}
        health_calls = []

        def health(urls, *args):
            health_calls.append(list(urls))
            calls.append("health")

        def smoke(*args):
            calls.append("smoke")
            return {"status": "VERIFIED"}

        report = execute_deployment(compiled, nodes, execution, Path(folder) / "result.json",
                                    threading.Event(), health=health, smoke=smoke)
        return report, calls, health_calls, nodes

    def test_both_nodes_start_before_leader_only_health_and_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            report, calls, health_calls, _ = self.deploy(folder)
            self.assertEqual(report["execution_status"], "SUCCEEDED")
            self.assertEqual(calls.count("n1.start_service"), 1)
            self.assertEqual(calls.count("n2.start_service"), 1)
            self.assertEqual(calls.count("n1.check_dependency"), 1)
            self.assertEqual(calls.count("n2.check_dependency"), 1)
            self.assertEqual(health_calls, [["http://192.0.2.1:18092/v1/models"]])
            self.assertLess(calls.index("n1.start_service"), calls.index("health"))
            self.assertLess(calls.index("n2.start_service"), calls.index("health"))
            self.assertEqual(calls[-1], "smoke")

    def test_peer_service_failure_cleans_both_nodes_and_releases_claims(self):
        with tempfile.TemporaryDirectory() as folder:
            report, calls, _, _ = self.deploy(folder, fail="n2.start_service")
            self.assertEqual(report["execution_status"], "FAILED")
            self.assertEqual(report["phase"], "services")
            self.assertEqual(report["cleanup_status"], "VERIFIED")
            for name in ("n1", "n2"):
                self.assertEqual(report["cleanup"][name]["cleanup_status"], "VERIFIED")
                HostGuard(Path(folder) / name, "other", "b" * 64).claim(["npu:0"])

    def test_dependency_failure_never_starts_either_node(self):
        with tempfile.TemporaryDirectory() as folder:
            report, calls, _, _ = self.deploy(folder, fail="n2.check_dependency")
            self.assertEqual(report["execution_status"], "FAILED")
            self.assertEqual(report["cleanup_status"], "VERIFIED")
            self.assertFalse(any("start_service" in call for call in calls))


if __name__ == "__main__":
    unittest.main()
