# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Tests for ONNX exporter functionality."""

from unittest.mock import Mock

import pytest
import torch

from exploy.exporter.core.exporter import ExportMode, OnnxEnvironmentExporter


class TestOnnxEnvironmentExporter:
    @pytest.fixture
    def mock_env(self):
        """Create a mock ExportableEnvironment."""
        env = Mock()
        env.decimation = 4

        # Mock context manager
        context_mgr = Mock()
        context_mgr.get_inputs.return_value = {"input1": torch.tensor([1.0])}
        context_mgr.get_input_names.return_value = ["input1"]
        context_mgr.get_outputs.return_value = {"output1": torch.tensor([2.0])}
        context_mgr.get_output_names.return_value = ["output1"]
        context_mgr.write_connections.return_value = None
        context_mgr.metadata = {"test": "metadata"}
        context_mgr.modules = []

        env.context_manager.return_value = context_mgr
        env.empty_actor_observations.return_value = torch.tensor([0.5])
        env.empty_actions.return_value = torch.tensor([0.1])
        env.compute_observations.return_value = torch.tensor([0.5])
        env.command_updates = []
        env.process_actions.return_value = None
        env.apply_actions.return_value = None
        env.metadata.return_value = {"env_key": "env_value"}

        return env

    @pytest.fixture
    def mock_actor(self):
        """Create a mock actor network."""
        actor = torch.nn.Linear(1, 1)
        actor.eval()
        return actor

    def test_forward_default_mode(self, mock_env, mock_actor):
        """Test forward pass in Default export mode."""
        exporter = OnnxEnvironmentExporter(
            env=mock_env,
            actor=mock_actor,
            verbose=False,
            opset_version=20,
            ir_version=11,
        )
        exporter.export_mode = ExportMode.Default

        input_data = {"input1": torch.tensor([1.0])}
        result = exporter.forward(input_data)

        # Should return (actions, observations, *output_data)
        assert len(result) >= 2
        assert isinstance(result[0], torch.Tensor)  # actions
        assert isinstance(result[1], torch.Tensor)  # observations

        # Verify environment methods were called
        mock_env.context_manager().write_connections.assert_called_once()
        mock_env.compute_observations.assert_called_once()
        mock_env.process_actions.assert_called_once()
        mock_env.apply_actions.assert_called_once()

    def test_forward_process_actions_mode(self, mock_env, mock_actor):
        """Test forward pass in ProcessActions export mode."""
        exporter = OnnxEnvironmentExporter(
            env=mock_env,
            actor=mock_actor,
            verbose=False,
            opset_version=20,
            ir_version=11,
        )
        exporter.export_mode = ExportMode.ProcessActions

        input_data = {"input1": torch.tensor([1.0])}
        result = exporter.forward(input_data)

        # Should return (actions, observations, *output_data)
        assert len(result) >= 2

        # In ProcessActions mode, compute_observations and process_actions should not be called
        mock_env.compute_observations.assert_not_called()
        mock_env.process_actions.assert_not_called()
        # But apply_actions should still be called
        mock_env.apply_actions.assert_called_once()


class TestFindDanglingInputs:
    @staticmethod
    def _make_model(input_names: list[str]):
        """Build a minimal ONNX model with the given graph input names."""
        import onnx

        inputs = [
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
            for name in input_names
        ]
        output = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1])
        node = onnx.helper.make_node("Identity", [input_names[0]], ["out"])
        graph = onnx.helper.make_graph([node], "test_graph", inputs, [output])
        return onnx.helper.make_model(graph)

    def test_reports_registered_inputs_missing_from_graph(self):
        from exploy.exporter.core.utils.onnx import find_dangling_inputs

        model = self._make_model(["a", "memory.m.in", "ctx.step_count"])

        dangling = find_dangling_inputs(model, ["a", "b", "memory.m.in", "memory.n.in"])

        assert dangling == ["b", "memory.n.in"]

    def test_empty_when_all_registered_inputs_are_graph_inputs(self):
        from exploy.exporter.core.utils.onnx import find_dangling_inputs

        model = self._make_model(["a", "b"])

        assert find_dangling_inputs(model, ["a", "b"]) == []
        assert find_dangling_inputs(model, []) == []


class TestConstructDecimationWrapper:
    @staticmethod
    def _make_model(op_type: str):
        """Build a minimal ONNX model computing ``y = op_type(x)``."""
        import onnx

        x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])
        y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])
        node = onnx.helper.make_node(op_type, ["x"], ["y"])
        return onnx.helper.make_model(onnx.helper.make_graph([node], "branch", [x], [y]))

    def test_step_mode_output_states_executed_branch(self):
        import numpy as np
        import onnxruntime as ort

        from exploy.exporter.core.utils.onnx import (
            STEP_MODE_NAME,
            StepMode,
            construct_decimation_wrapper,
        )

        model = construct_decimation_wrapper(
            model_a=self._make_model("Identity"),
            model_b=self._make_model("Neg"),
            name_a="default",
            name_b="process_actions",
            decimation=2,
            opset_version=17,
            ir_version=8,
        )
        session = ort.InferenceSession(model.SerializeToString())

        for step_count in range(4):
            y, step_mode = session.run(
                ["y", STEP_MODE_NAME],
                {
                    "ctx.step_count": np.array(step_count, dtype=np.int32),
                    "x": np.ones(1, np.float32),
                },
            )
            is_policy_step = step_count % 2 == 0
            assert step_mode == (StepMode.POLICY if is_policy_step else StepMode.PROCESS_ACTIONS)
            assert y[0] == (1.0 if is_policy_step else -1.0)


class TestIsNoOpGraph:
    MEMORY_IO_NAMES = {"memory.m.out": "memory.m.in"}

    @staticmethod
    def _make_model(nodes, input_names: list[str], output_names: list[str]):
        """Build a minimal ONNX model with float inputs and outputs of shape [1]."""
        import onnx

        def value_info(name):
            return onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])

        graph = onnx.helper.make_graph(
            nodes,
            "graph",
            [value_info(name) for name in input_names],
            [value_info(name) for name in output_names],
            initializer=[onnx.helper.make_tensor("two", onnx.TensorProto.FLOAT, [1], [2.0])],
        )
        return onnx.helper.make_model(graph)

    def test_outputs_depending_only_on_passed_through_memory(self):
        import onnx

        from exploy.exporter.core.utils.onnx import is_no_op_graph

        model = self._make_model(
            [
                onnx.helper.make_node("Identity", ["memory.m.in"], ["m_copy"]),
                onnx.helper.make_node("Identity", ["m_copy"], ["memory.m.out"]),
                onnx.helper.make_node("Add", ["memory.m.in", "two"], ["out"]),
                onnx.helper.make_node("Identity", ["x"], ["actions"]),
            ],
            input_names=["memory.m.in", "x"],
            output_names=["memory.m.out", "out", "actions"],
        )

        assert is_no_op_graph(model, self.MEMORY_IO_NAMES, ignored_outputs=("actions",))
        assert not is_no_op_graph(model, self.MEMORY_IO_NAMES)

    def test_output_depending_on_non_memory_input(self):
        import onnx

        from exploy.exporter.core.utils.onnx import is_no_op_graph

        model = self._make_model(
            [
                onnx.helper.make_node("Identity", ["memory.m.in"], ["memory.m.out"]),
                onnx.helper.make_node("Add", ["memory.m.in", "x"], ["out"]),
            ],
            input_names=["memory.m.in", "x"],
            output_names=["memory.m.out", "out"],
        )

        assert not is_no_op_graph(model, self.MEMORY_IO_NAMES)

    def test_modified_memory(self):
        import onnx

        from exploy.exporter.core.utils.onnx import is_no_op_graph

        model = self._make_model(
            [onnx.helper.make_node("Add", ["memory.m.in", "two"], ["memory.m.out"])],
            input_names=["memory.m.in"],
            output_names=["memory.m.out"],
        )

        assert not is_no_op_graph(model, self.MEMORY_IO_NAMES)

    def test_subgraph_and_random_nodes(self):
        import onnx

        from exploy.exporter.core.utils.onnx import is_no_op_graph

        branch = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["memory.m.in"], ["branch_out"])],
            "branch",
            [],
            [onnx.helper.make_tensor_value_info("branch_out", onnx.TensorProto.FLOAT, [1])],
        )
        with_subgraph = self._make_model(
            [
                onnx.helper.make_node("Identity", ["memory.m.in"], ["memory.m.out"]),
                onnx.helper.make_node("Constant", [], ["cond"], value_int=1),
                onnx.helper.make_node(
                    "If", ["cond"], ["out"], then_branch=branch, else_branch=branch
                ),
            ],
            input_names=["memory.m.in"],
            output_names=["memory.m.out", "out"],
        )
        with_random = self._make_model(
            [
                onnx.helper.make_node("Identity", ["memory.m.in"], ["memory.m.out"]),
                onnx.helper.make_node("RandomNormalLike", ["memory.m.in"], ["out"]),
            ],
            input_names=["memory.m.in"],
            output_names=["memory.m.out", "out"],
        )

        assert not is_no_op_graph(with_subgraph, self.MEMORY_IO_NAMES)
        assert not is_no_op_graph(with_random, self.MEMORY_IO_NAMES)


class TestConstructPolicyModel:
    def test_step_mode_output_is_policy(self):
        import numpy as np
        import onnx
        import onnxruntime as ort

        from exploy.exporter.core.utils.onnx import (
            STEP_MODE_NAME,
            StepMode,
            construct_policy_model,
        )

        x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])
        y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])
        node = onnx.helper.make_node("Neg", ["x"], ["y"])
        model = onnx.helper.make_model(
            onnx.helper.make_graph([node], "policy", [x], [y]),
            opset_imports=[onnx.helper.make_operatorsetid("", 17)],
        )

        model = construct_policy_model(model, ir_version=8)
        session = ort.InferenceSession(model.SerializeToString())
        y, step_mode = session.run(["y", STEP_MODE_NAME], {"x": np.ones(1, np.float32)})

        assert model.ir_version == 8
        assert step_mode == StepMode.POLICY
        assert y[0] == -1.0
