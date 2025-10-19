import torch
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel
from segment_anything import sam_model_registry, SamPredictor
import gradio as gr

print("Loading Models.....")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load Image
image_path = r"C:\Users\nirua\Documents\VisionLang_Pipeline\Samples\Cat_November_2010-1a.jpg"
try:
    # Load from CLIP
    image_pil = Image.open(image_path)
    if image_pil.mode != 'RGB':
        image_pil = image_pil.convert('RGB')

    # Load the SAM 
    image_cv = cv2.imread(image_path)
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    print(f"Image Loaded: {image_cv.shape}")

except Exception as e:
    print(f"Error loading image.....{e}")
    exit()

# Testing with both text and image with CLIP 
print("\n === Testing With CLIP for text and image === ")
try:
    texts = ["a dog", "a cat", "a man on a bike", "a bird", "a house", "a car"] # <---- The provided texts are for test purposes. 
    print(f"Testing with texts: {texts}")

    #Process with both text and image 
    inputs = clip_processor(text=texts, images=image_pil, return_tensors="pt", padding=True)
    print("CLIP Processor worked with image and text")

    # Get similarity scores
    outputs = clip_model(**inputs)
    logits_per_image = outputs.logits_per_image # Similarity scores
    probs = logits_per_image.softmax(dim=1) # convert to probablities

    print("\n CLIP Results: ")
    for text, prob in zip(texts, probs[0].tolist()):
        print(f" {text:<15}: {prob:.4f} ({prob*100:.1f} %)")
    
    # Find the best match 
    best_idx = torch.argmax(probs[0])
    best_text = texts[best_idx]
    best_prob = probs[0][best_idx].item()
    print(f"\n Best Match: '{best_idx}' with {best_prob*100} confidence")

except Exception as e:
    print(f"Error with CLIP text+image processing: {e}")
    import traceback
    traceback.print_exc()

# Test with SAM segmentation 
print("\n ---- Testing SAM segmentation ----")
try:
    sam_checkpoint = "sam_vit_b_01ec64.pth"
    sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
    predictor = SamPredictor(sam)

    predictor.set_image(image_cv)
    print("SAM image set successfully")

    test_points = [
        ([300, 200], "Center point"),
        ([150, 150], "Upper left area"),
        ([400, 300], "Lower right area")
    ]

    for point_coords, description in test_points:
        input_point = np.array([point_coords])
        input_label = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        
        print(f"\n SAM results for {description} {point_coords}:")
        print(f" Generated {len(masks)} masks")
        print(f" Best Score: {scores[0]:.3f}")

        # Show the best mask 
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(point_coords[0], point_coords[1], 'ro', markersize=8)
        plt.title("Original + Click Point")
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(image_cv, cmap='viridis')
        plt.plot(masks[0], alpha=0.6, cmap='viridis')
        plt.title(f"Mask (Score: {scores:.3f})")
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(masks[0], alpha=0.6, cmap='viridis')
        plt.plot(point_coords[0], point_coords[1], 'ro', markersize=8)
        plt.title(f"Overlay - {description}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        break 
except Exception as e:
    print(f"Error with SAM: {e}")

print("\n--- Pipeline Complete! ---")
print("🔥 Now you have:")
print("   • CLIP telling you WHAT is in the image")
print("   • SAM showing you WHERE objects are located")
print("   • Together they give semantic segmentation!")

def inference(files):
    if files is None:
        return []
    try:
        image_pil = Image.open(files).convert("RGB")
        #Rerun the CLIP 
        inputs = clip_processor(text=texts, images=image_pil, return_tensors="pt", padding=True)
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)

        best_idx = torch.argmax(probs[0])
        best_text = texts[best_idx]
        best_prob = probs[0][best_idx].item()
        clip_result = f"🏆 Best match: {best_text} ({best_prob*100:.1f}%)"

        #Rerun the SAM 
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        predictor.set_image(image_cv)

        h, w, _ = image_cv.shape
        input_point = np.array([[w//2, h//2]])
        input_label = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        # Create Overlay 
        overlay = image_cv.copy()
        overlay[masks[0]] = overlay[masks[0]] * 0.5 + np.array([255, 255, 0]) * 0.5
        overlay_pil = Image.fromarray(overlay.astype(np.uint8))

        return [overlay_pil]
    except Exception as e:
        print(f"Error in inference: {e}")
        return []
    
       
with gr.Blocks() as demo:
    gr.Markdown("CLIP + SAM")
    image_input = gr.File(file_types=["image"], label="Upload Image")
    output_gallery = gr.Gallery(label="Results", columns=2, height="auto")

    image_input.change(inference, inputs=image_input, outputs=output_gallery    )

demo.launch()
