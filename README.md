⚙️ 4️⃣ Soluções para o erro de quantização

Aqui estão as formas de corrigir dependendo do caso:

✅ Opção 1: Desquantizar antes da conversão

Converta seu modelo .tflite para versão float32 antes de gerar o .onnx.

Use o script abaixo:

import tensorflow as tf

# Carrega o modelo quantizado
interpreter = tf.lite.Interpreter(model_path="model_quant.tflite")
interpreter.allocate_tensors()

# Converte novamente para float32
converter = tf.lite.TFLiteConverter.from_saved_model("path/to/saved_model")
converter.optimizations = []  # remove quantização
converter.target_spec.supported_types = [tf.float32]
tflite_model_float = converter.convert()

with open("model_float.tflite", "wb") as f:
    f.write(tflite_model_float)


Depois converta o .tflite float32 para ONNX novamente:

tflite2onnx model_float.tflite model.onnx

✅ Opção 2: Converter ONNX quantizado para float antes do PyTorch

Use onnxruntime.quantization para desquantizar o modelo ONNX:

from onnxruntime.quantization import quant_utils
import onnx

model = onnx.load("model.onnx")
dequantized_model = quant_utils.dequantize_static(model)
onnx.save(dequantized_model, "model_dequant.onnx")


Aí sim:

from onnx2pytorch import ConvertModel
onnx_model = onnx.load("model_dequant.onnx")
pytorch_model = ConvertModel(onnx_model)

✅ Opção 3: Usar intermediário TensorFlow

Se o modelo tiver muitas operações especiais, tente:

TFLite → TensorFlow SavedModel → ONNX → PyTorch


Usando tf.lite.Interpreter para exportar o grafo:

import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
tf_model = tf.lite.experimental.load_delegate("model.tflite")
tf.saved_model.save(tf_model, "saved_model")

# Depois use tf2onnx
python -m tf2onnx.convert --saved-model saved_model --output model.onnx
