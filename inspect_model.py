
import json

config_path = "models/plant_disease_model.keras/config.json"

with open(config_path, "r", encoding="utf-8") as file:
    config = json.load(file)

model_config = config["config"]

print("Model name:", model_config.get("name"))
print("\nLayer details:\n")

for layer in model_config.get("layers", []):
    layer_name = layer.get("class_name")
    layer_config = layer.get("config", {})

    print(f"Layer: {layer_name}")
    print(f"Name: {layer_config.get('name')}")

    if layer_name == "InputLayer":
        print("Input shape:", layer_config.get("batch_shape"))

    if layer_name == "Dense":
        print("Units:", layer_config.get("units"))
        print("Activation:", layer_config.get("activation"))

    print("-" * 40)
