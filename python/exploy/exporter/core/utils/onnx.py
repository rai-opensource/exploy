# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from collections.abc import Collection, Mapping, Sequence
from enum import IntEnum

import onnx

# Name of the int32 output that states which branch of the model was executed (see StepMode).
STEP_MODE_NAME = "ctx.step_mode"


class StepMode(IntEnum):
    """Branch executed by the model in a step. Keep aligned with ``StepMode`` in context.hpp."""

    UNDEFINED = 0
    POLICY = 1
    PROCESS_ACTIONS = 2


def find_dangling_inputs(
    model: onnx.ModelProto,
    registered_input_names: Sequence[str],
) -> list[str]:
    """Find registered inputs that are not inputs of the ONNX graph.

    The exporter wires graph inputs by object identity: a registered input becomes an ONNX graph
    input only if the exact tensor object it holds is read while tracing the environment. Inputs
    whose tensors are never touched (e.g. a derived quantity that is recomputed instead of read
    from its stored leaf) are silently dropped by ``torch.onnx.export``.

    Args:
        model: The exported ONNX model.
        registered_input_names: Input names registered with the context manager.

    Returns:
        The registered input names missing from the model's graph inputs, in registration order.
    """
    graph_input_names = {graph_input.name for graph_input in model.graph.input}
    return [name for name in registered_input_names if name not in graph_input_names]


def is_no_op_graph(
    model: onnx.ModelProto,
    memory_io_names: Mapping[str, str],
    ignored_outputs: Collection[str] = (),
) -> bool:
    """Check whether a model only re-emits state that is held in memory.

    This holds if all nodes are deterministic, every memory output is passed through unchanged
    from its memory input, and all other outputs depend only on memory inputs and constants.
    Evaluating such a model again with the memory fed back from a previous evaluation of a model
    that ends with the same computation reproduces that evaluation's outputs, i.e. the evaluation
    has no effect.

    Args:
        model: The ONNX model to check.
        memory_io_names: Maps each memory output name to its memory input name.
        ignored_outputs: Output names excluded from the check.

    Returns:
        True if the model is a no-op, False otherwise.
    """
    graph = model.graph
    # Also rejects ops with subgraphs, whose outer-scope reads the dependency walk below misses.
    opsets = {opset.domain: opset.version for opset in model.opset_import}
    for node in graph.node:
        try:
            schema = onnx.defs.get_schema(node.op_type, opsets[node.domain], node.domain)
        except (KeyError, onnx.defs.SchemaError):
            return False
        if schema.node_determinism != onnx.defs.OpSchema.NodeDeterminism.Deterministic:
            return False

    producers = {out: node for node in graph.node for out in node.output}
    output_names = [o.name for o in graph.output if o.name not in ignored_outputs]

    for name in output_names:
        if name not in memory_io_names:
            continue
        source = name
        while source in producers and producers[source].op_type == "Identity":
            source = producers[source].input[0]
        if source != memory_io_names[name]:
            return False

    stack, visited = output_names, set()
    while stack:
        name = stack.pop()
        if name not in visited:
            visited.add(name)
            stack.extend(producers[name].input if name in producers else ())

    reached_inputs = visited & {i.name for i in graph.input}
    return reached_inputs <= set(memory_io_names.values())


def construct_policy_model(
    model: onnx.ModelProto,
    ir_version: int,
    extra_inputs: Sequence[onnx.ValueInfoProto] = (),
) -> onnx.ModelProto:
    """Add a constant ``ctx.step_mode`` output stating ``StepMode.POLICY`` to a model.

    Used instead of ``construct_decimation_wrapper`` when the model runs at policy rate.

    Args:
        model: The ONNX policy model. Modified in place.
        ir_version: ONNX IR version to use.
        extra_inputs: Inputs to add to the model if missing, e.g. memory inputs that the policy
            overwrites without reading but whose memory outputs the controller feeds back.

    Returns:
        The modified model.
    """
    input_names = {i.name for i in model.graph.input}
    for extra_input in extra_inputs:
        if extra_input.name not in input_names:
            model.graph.input.add().CopyFrom(extra_input)
    model.graph.node.append(
        onnx.helper.make_node(
            "Constant",
            inputs=[],
            outputs=[STEP_MODE_NAME],
            value=onnx.helper.make_tensor(
                "step_mode_policy", onnx.TensorProto.INT32, (), [StepMode.POLICY]
            ),
        )
    )
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(STEP_MODE_NAME, onnx.TensorProto.INT32, [])
    )
    model.ir_version = ir_version
    onnx.checker.check_model(model)
    return model


def _copy_value_info(value_info: onnx.ValueInfoProto) -> onnx.ValueInfoProto:
    """
    Create a copy of an ONNX ValueInfoProto with the same name, type, and shape.
    Args:
        value_info: The ValueInfoProto to copy.
    Returns:
        A copy of the input ValueInfoProto.
    """
    return onnx.helper.make_tensor_value_info(
        value_info.name,
        value_info.type.tensor_type.elem_type,
        [d.dim_value if d.dim_value > 0 else None for d in value_info.type.tensor_type.shape.dim],
    )


def construct_decimation_wrapper(
    model_a: onnx.ModelProto,
    model_b: onnx.ModelProto,
    name_a: str,
    name_b: str,
    decimation: int,
    opset_version: int,
    ir_version: int,
) -> onnx.ModelProto:
    """
    Wraps two ONNX models with decimation logic. Executes model_a if (step_count % decimation == 0), otherwise model_b.
    The executed branch is exposed as the int32 output ``ctx.step_mode`` (see ``StepMode``):
    ``POLICY`` when model_a was executed, ``PROCESS_ACTIONS`` otherwise.
    Args:
        model_a: ONNX submodel for decimation event.
        model_b: ONNX submodel for other steps.
        name_a: Name for model_a graph.
        name_b: Name for model_b graph.
        decimation: Decimation factor.
        opset_version: ONNX opset version to use.
        ir_version: ONNX IR version to use.
    Returns:
        An ONNX ModelProto with fixed periodic conditional branching.
    """
    time_input = onnx.helper.make_tensor_value_info("ctx.step_count", onnx.TensorProto.INT32, [])

    # Combine inputs and outputs from both models
    inputs = list(
        {i.name: _copy_value_info(i) for m in [model_a, model_b] for i in m.graph.input}.values()
    )
    outputs = list(
        {o.name: _copy_value_info(o) for m in [model_a, model_b] for o in m.graph.output}.values()
    )
    step_mode_output = onnx.helper.make_tensor_value_info(
        STEP_MODE_NAME, onnx.TensorProto.INT32, []
    )

    decimation_const = onnx.helper.make_tensor(
        "decimation", onnx.TensorProto.INT32, (), [decimation]
    )
    zero_const = onnx.helper.make_tensor("zero", onnx.TensorProto.INT32, (), [0])
    mod_node = onnx.helper.make_node("Mod", ["ctx.step_count", "decimation"], ["is_event"])
    eq_node = onnx.helper.make_node("Equal", ["is_event", "zero"], ["cond"])
    policy_mode_const = onnx.helper.make_tensor(
        "step_mode_policy", onnx.TensorProto.INT32, (), [StepMode.POLICY]
    )
    process_actions_mode_const = onnx.helper.make_tensor(
        "step_mode_process_actions", onnx.TensorProto.INT32, (), [StepMode.PROCESS_ACTIONS]
    )
    step_mode_node = onnx.helper.make_node(
        "Where", ["cond", "step_mode_policy", "step_mode_process_actions"], [STEP_MODE_NAME]
    )

    model_a.graph.name = name_a
    model_b.graph.name = name_b

    # Remove submodel inputs (will be passed by parent graph)
    for g in (model_a.graph, model_b.graph):
        del g.input[:]

    # Branching node
    if_node = onnx.helper.make_node(
        "If",
        inputs=["cond"],
        outputs=[o.name for o in outputs],
        then_branch=model_a.graph,
        else_branch=model_b.graph,
    )

    parent_graph = onnx.helper.make_graph(
        nodes=[mod_node, eq_node, step_mode_node, if_node],
        name="decimation_wrapper",
        inputs=[time_input] + inputs,
        outputs=outputs + [step_mode_output],
        initializer=[decimation_const, zero_const, policy_mode_const, process_actions_mode_const],
    )

    model = onnx.helper.make_model(
        parent_graph,
        producer_name="construct_decimation_wrapper",
        opset_imports=[onnx.helper.make_operatorsetid("", opset_version)],
        ir_version=ir_version,
    )
    onnx.checker.check_model(model)
    return model
