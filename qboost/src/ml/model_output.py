import cnn
import efficientnet
import mobilenet
import resnet
import svm


def get_model_outputs(image_path):
    return {
        "cnn": cnn.predict_proba(image_path),
        "mobilenet": mobilenet.predict_proba(image_path),
        "resnet": resnet.predict_proba(image_path),
        "efficientnet": efficientnet.predict_proba(image_path),
        "svm": svm.predict_proba(image_path),
    }


if __name__ == "__main__":
    outputs = get_model_outputs("../../data/Dog/1.jpg")
    for name, prob in outputs.items():
        print(f"{name:14s}: {prob:.4f}")
