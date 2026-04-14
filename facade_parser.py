import torch
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def parse_facade(image_path, output_path="result.png"):
    print(f"Loading model and processing image: {image_path}")
    
    # Load model and processor
    model_name = "Xpitfire/segformer-finetuned-segments-cmp-facade"
    processor = SegformerImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name)
    
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # shape (batch_size, num_labels, height/4, width/4)

    # Upsample logits to original image size
    upsampled_logits = F.interpolate(
        logits,
        size=image.size[::-1], # (height, width)
        mode="bilinear",
        align_corners=False,
    )

    # Get the segmentation map
    pred_seg = upsampled_logits.argmax(dim=1)[0].numpy()

    # Define color map for CMP Facade (12 classes)
    # 0: unknown, 1: background, 2: facade, 3: window, 4: door, 5: cornice, 6: sill, 7: balcony, 8: blind, 9: molding, 10: deco, 11: pillar, 12: shop
    color_map = {
        0: [0, 0, 0],         # unknown
        1: [128, 0, 0],       # background
        2: [128, 128, 0],     # facade
        3: [0, 128, 0],       # window
        4: [128, 0, 128],     # door
        5: [0, 128, 128],     # cornice
        6: [0, 0, 128],       # sill
        7: [255, 255, 255],   # balcony
        8: [255, 0, 0],       # blind
        9: [0, 255, 0],       # molding
        10: [0, 0, 255],      # deco
        11: [255, 255, 0],    # pillar
        12: [255, 0, 255]     # shop
    }
    
    labels = {
        0: "unknown", 1: "background", 2: "facade", 3: "window", 4: "door", 5: "cornice",
        6: "sill", 7: "balcony", 8: "blind", 9: "molding", 10: "deco", 11: "pillar", 12: "shop"
    }

    # Create RGB mask
    h, w = pred_seg.shape
    color_seg = np.zeros((h, w, 3), dtype=np.uint8)
    for label, color in color_map.items():
        color_seg[pred_seg == label] = color

    # Overlay on original image
    alpha = 0.5
    overlay = (np.array(image) * (1 - alpha) + color_seg * alpha).astype(np.uint8)

    # Visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.imshow(color_seg)
    plt.title("Segmentation Mask")
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay Result")
    plt.axis("off")
    
    # Add legend
    handles = [plt.Rectangle((0,0),1,1, color=np.array(c)/255.0) for c in color_map.values()]
    plt.figlegend(handles, labels.values(), loc='lower center', ncol=4)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default="facade_parsing_result.png", help="Path to output image")
    args = parser.parse_args()
    
    parse_facade(args.image, args.output)
