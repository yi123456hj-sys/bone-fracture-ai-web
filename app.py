import os
import torch
import timm
import torch.nn.functional as F

from PIL import Image
from flask import Flask, render_template, request, jsonify
from torchvision import transforms

APP_TITLE = "AI Bone Fracture Classification"
MODEL_PATH = "final_web_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

app = Flask(__name__)

infer_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

CLASS_TRANSLATIONS = {
    "Avulsion fracture": {"zh": "撕脱性骨折", "en": "Avulsion fracture", "ko": "견열 골절"},
    "Comminuted fracture": {"zh": "粉碎性骨折", "en": "Comminuted fracture", "ko": "분쇄 골절"},
    "Fracture Dislocation": {"zh": "骨折脱位", "en": "Fracture dislocation", "ko": "골절 탈구"},
    "Greenstick fracture": {"zh": "青枝骨折", "en": "Greenstick fracture", "ko": "생목 골절"},
    "Hairline Fracture": {"zh": "细微骨折 / 裂纹骨折", "en": "Hairline fracture", "ko": "실금 골절"},
    "Impacted fracture": {"zh": "嵌插骨折", "en": "Impacted fracture", "ko": "감입 골절"},
    "Longitudinal fracture": {"zh": "纵向骨折", "en": "Longitudinal fracture", "ko": "종상 골절"},
    "Oblique fracture": {"zh": "斜形骨折", "en": "Oblique fracture", "ko": "사선 골절"},
    "Pathological fracture": {"zh": "病理性骨折", "en": "Pathological fracture", "ko": "병적 골절"},
    "Spiral Fracture": {"zh": "螺旋骨折", "en": "Spiral fracture", "ko": "나선 골절"},
}


def load_checkpoint():
    if not os.path.exists(MODEL_PATH):
        print(f"WARNING: Model file not found: {MODEL_PATH}")
        return None, None, []

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]
    num_classes = len(classes)

    model1 = timm.create_model("convnext_base", pretrained=False, num_classes=num_classes)
    model2 = timm.create_model("efficientnet_b3", pretrained=False, num_classes=num_classes)

    model1.load_state_dict(checkpoint["model1_state_dict"])
    model2.load_state_dict(checkpoint["model2_state_dict"])

    model1.to(DEVICE).eval()
    model2.to(DEVICE).eval()
    return model1, model2, classes


model1, model2, classes = load_checkpoint()


def translate_class(class_name, lang):
    return CLASS_TRANSLATIONS.get(class_name, {}).get(lang, class_name)


def predict_image(image, lang="zh"):
    if model1 is None or model2 is None:
        raise RuntimeError("模型文件 final_web_model.pth 不存在，请把它放到项目根目录。")

    image = image.convert("RGB")

    tta_images = [
        infer_tf(image),
        infer_tf(image.transpose(Image.FLIP_LEFT_RIGHT)),
        infer_tf(image.rotate(8)),
        infer_tf(image.rotate(-8)),
    ]

    batch = torch.stack(tta_images).to(DEVICE)

    with torch.no_grad():
        out1 = model1(batch)
        out2 = model2(batch)
        logits = 0.6 * out1 + 0.4 * out2
        probs = F.softmax(logits, dim=1)
        avg_probs = probs.mean(dim=0)
        top_probs, top_indices = torch.topk(avg_probs, k=min(3, len(classes)))

    results = []
    for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
        raw_name = classes[idx]
        results.append({
            "class_raw": raw_name,
            "class_name": translate_class(raw_name, lang),
            "probability": float(prob),
            "percent": round(float(prob) * 100, 2),
        })
    return results


@app.route("/")
def index():
    return render_template("index.html", title=APP_TITLE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        lang = request.form.get("lang", "zh")
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No image uploaded"}), 400
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"success": False, "error": "Empty filename"}), 400
        image = Image.open(file.stream)
        results = predict_image(image, lang=lang)
        return jsonify({"success": True, "results": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
