import os
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

out_dir = r"G:\moto_temp\qnn_llm\test_add"
os.makedirs(out_dir, exist_ok=True)
onnx_path = os.path.join(out_dir, "add.onnx")
ctx_onnx_path = os.path.join(out_dir, "add_ctx.onnx")

# Build QDQ uint8 Add model: (in0 + in1) -> out
# Actually, let's build a simple float32 Add with QLinearAdd or QDQ, or even simple float32 Add (ORT QNN supports fp32 on HTP via fp16/cast or QDQ)
# Let's use standard QDQ uint8 Add: DequantizeLinear -> Add -> QuantizeLinear
nodes = [
    helper.make_node("DequantizeLinear", ["in0", "s", "zp"], ["in0_f"]),
    helper.make_node("DequantizeLinear", ["in1", "s", "zp"], ["in1_f"]),
    helper.make_node("Add", ["in0_f", "in1_f"], ["out_f"]),
    helper.make_node("QuantizeLinear", ["out_f", "s", "zp"], ["out"]),
]
inits = [
    helper.make_tensor("s", TensorProto.FLOAT, [], [1.0]),
    helper.make_tensor("zp", TensorProto.UINT8, [], [0]),
]
graph = helper.make_graph(
    nodes,
    "add_test",
    [
        helper.make_tensor_value_info("in0", TensorProto.UINT8, [1, 4]),
        helper.make_tensor_value_info("in1", TensorProto.UINT8, [1, 4]),
    ],
    [helper.make_tensor_value_info("out", TensorProto.UINT8, [1, 4])],
    initializer=inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.save(model, onnx_path)

capi_dir = os.path.join(os.path.dirname(ort.__file__), "capi")
qnn_htp = os.path.join(capi_dir, "QnnHtp.dll")

so = ort.SessionOptions()
so.add_session_config_entry("ep.context_enable", "1")
so.add_session_config_entry("ep.context_file_path", ctx_onnx_path)
so.add_session_config_entry("ep.context_embed_mode", "0")

if os.path.exists(ctx_onnx_path):
    os.remove(ctx_onnx_path)

sess = ort.InferenceSession(
    onnx_path,
    sess_options=so,
    providers=["QNNExecutionProvider"],
    provider_options=[{
        "backend_path": qnn_htp,
        "htp_arch": "69",
        "vtcm_mb": "2",
        "qnn_context_priority": "high",
    }],
)
print("Compiled OK! Files in", out_dir, ":", os.listdir(out_dir))
