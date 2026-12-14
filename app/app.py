"""Gradio demo: upload a breast ultrasound image, get class probabilities and a Grad-CAM heatmap.

Usage:
    python app/app.py --checkpoint outputs/busi_efficientnet/best.pt
"""
from __future__ import annotations

import argparse

import gradio as gr

from bcd.predict import Predictor

DISCLAIMER = ("**Research demo only — not a medical device.** Predictions must not be used "
              "for diagnosis or treatment decisions.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/busi_efficientnet/best.pt")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()

    predictor = Predictor(a.checkpoint)

    def infer(img):
        if img is None:
            return None, None
        probs, cam = predictor(img, with_cam=True)
        return probs, cam

    demo = gr.Interface(
        fn=infer,
        inputs=gr.Image(type="pil", label="Breast ultrasound image"),
        outputs=[gr.Label(num_top_classes=len(predictor.classes), label="Prediction"),
                 gr.Image(type="pil", label="Grad-CAM (regions driving the prediction)")],
        title="Breast Cancer Detection from Ultrasound",
        description=DISCLAIMER,
        flagging_mode="never",
    )
    demo.launch(share=a.share)


if __name__ == "__main__":
    main()
