import torch 
from PIL import Image 
import cv2
import numpy as np 
import matplotlib.pyplot as plt 
from transformers import CLIPProcessor, CLIPModel
from segment_anything import SamPredictor, sam_model_registry
import gradio as gr 

from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image 
import requests
from io import BytesIO

print("Loading Models......")
#Loading the CLIP model 
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("CLIP Loaded")

#loading segmentation model 
sam_checkpoint = "sam_vit_b_01ec64.pth"
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
predictor = SamPredictor(sam)
print("SAM loaded")

#Load the new AI generation models 
try:
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
         "runwayml/stable-diffusion-v1-5",
         controlnet=controlnet,
         torch_dtype=torch.float16,
         safety_checker=None,
         requires_safety_checker=False
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    print("ControlNet + Stable diffusion loaded")

except Exception as e:
    print(f"Loading Failed: {e}")
    pipe = None 

#Helper function 
def create_control_image_from_mask(mask, image_shape):
    """
    
    This function converts your SAM mask into something ControlNet can understand

    """

    #start with a blank image 
    control_image = np.zeros(image_shape[:2], dtype=np.uint8)

    #Find the outline contours of the mask 
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Draw these contours as white lines on black background 
    cv2.drawContours(control_image, contours, -1, 255, 2)
    
    #convert to RGB (ControlNet expects 3 channel images)
    control_image_3ch = cv2.cvtColor(control_image, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(control_image_3ch)

#Main pipeline function 
def ultimate_pipeline(uploaded_file, generation_prompt="a robot cat, cyberpunk style, highly detailed", 
                         text_prompts="a dog, a cat, a man on a bike, a bird, a house, a car",
                         point_x=300, point_y=200):
    
    if uploaded_file is None:
        return None, None, "Please Upload Image"
    
    results_text = "ULTIMATE AI PIPELINE: \n\n"
    try:
        image_pil = Image.open(uploaded_file).convert("RGB")
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_BGR2RGB)
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        results_text += f"Image Loaded: {image_cv.shape}\n\n"

        #CLIP Analysis 
        texts = [t.strip() for t in text_prompts.split(',')]
        inputs = clip_processor(text=texts, images=image_pil, return_tensors="pt", padding=True)
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)

        best_idx = torch.argmax(probs[0])
        best_text = texts[best_idx]
        best_prob = probs[0][best_idx].item()

        #Record the CLIP results 
        results_text += "CLIP Analysis: \n"
        for text, prob in zip(texts, probs[0].tolist()):
            results_text += f" {text}: {prob*100:.1f}\n\n"
        results_text += f"Best Match: {best_text} ({best_prob*100:.1f}%)\n\n"

        #SAM Segmentation 
        predictor.set_image(image_cv)
        input_point = np.array([[point_x, point_y]])
        input_label = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )

        best_mask = masks[0]
        results_text += f"SAM Segmentation:\n"
        results_text += f"  Click Point: ({point_x}, {point_y})\n"
        results_text += f"  Generated {len(masks)} masks\n"
        results_text += f"  Best Score: {scores[0]:.3f}\n\n"

        #create a comprehensive visualization 
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle("ULTIMATE AI PIPELINE: CLIP + SAM + STABLE DIFFUSION", fontsize=16)
        
        # Top Row: Show the original pipeline results
        axes[0, 0].imshow(image_cv)
        axes[0, 0].plot(point_x, point_y, 'ro', markersize=10)
        axes[0, 0].set_title("Original + Click")
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(best_mask, cmap='viridis')
        axes[0, 1].set_title(f"SAM Mask (Score: {scores[0]:.3f})")
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(image_cv)
        axes[0, 2].imshow(best_mask, alpha=0.7, cmap='viridis')
        axes[0, 2].plot(point_x, point_y, 'ro', markersize=8)
        axes[0, 2].set_title("Mask Overlay")
        axes[0, 2].axis('off')

        #AI Image generation 
        generated_image = None
        if pipe is not None:
            try:
                results_text += "STABLE DIFFUSION + CONTROLNET:\n"

                #Convert SAM into a control shape 
                control_image = create_control_image_from_mask(best_mask, image_cv.shape)
                results_text += f" Control Image created from mask: \n"
                results_text += f" Generation Prompt: '{generated_image}'\n"

                generated_image = pipe(
                    prompt=generation_prompt,
                    image=control_image,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    controlnet_conditioning_scale=1.0,
                ).images[0]

                results_text += " Image Generated Successfully!\n\n"

                #show the generation results
                axes[1, 0].imshow(control_image)
                axes[1, 0].set_title("Control Image\n(From SAM Mask)")
                axes[1, 0].axis('off')
                
                axes[1, 1].imshow(generated_image)
                axes[1, 1].set_title("Generated Image\n(Stable Diffusion)")
                axes[1, 1].axis('off')
                
                axes[1, 2].imshow(np.hstack([np.array(image_pil), np.array(generated_image)]))
                axes[1, 2].set_title("Before → After")
                axes[1, 2].axis('off')

            except Exception as e:
                results_text += f" Generation Failed: {e}\n\n"
                #If generation fails, show error message 
                for i in range(3):
                    axes[1, i].text(0.5, 0.5, f"Generation\nFailed: \n{str(e)[:50]}...", 
                                    transform=axes[1, i].transAxes, ha='center', va='center')
                    axes[1, i].axis('off')
        else:
            results_text += "ControlNet Not available - showing CLIP and SAM results only\n\n"
            for i in range(3):
                axes[1, i].text(0.5, 0.5, 'ControlNet\nNot Loaded', 
                                transform=axes[1, i].transAxes, ha='center', va='center')
                axes[1, i].axis('off')
        plt.tight_layout()
        plt.savefig("Ultimate_Pipline_results.png", dpi=150, bbox_inches='tight')
        plt.close()

        result_image = Image.open("Ultimate_Pipline_results.png")

        results_text += "PIPELINE COMPLETE!\n"
        results_text += "This is what we achieved:\n"
        results_text += "  • CLIP identified objects in your image\n"
        results_text += "  • SAM precisely segmented the target object\n"
        results_text += "  • ControlNet generated a new version following the same layout\n"
        results_text += "  • You now have an AI-powered photo transformation tool!"

        return generated_image, result_image, results_text
    
    except Exception as e:
        import traceback
        error_msg = f"Pipeline failed: {e}\n\n Traceback: \n{traceback.format_exc()}"
        return None, None, error_msg
    
with gr.Blocks(title="Ultimate AI Pipeline") as demo:
    gr.Markdown("#ULTIMATE AI PIPELINE")
    gr.Markdown("##CLIP + SAM + STABLE DIFFUSION + CONTROLNET")
    gr.Markdown("###Upload an image, segment objects, and generate new AI Versions!")

    with gr.Row():
        with gr.Column():
            #User inputs 
            input_image = gr.File(file_types=["image"], label="Upload your image")

            generation_prompt = gr.Textbox(
                value="a robot cat, cyberpunk style, highly detailed, 8k",
                label="Generation Prompt (what to create)",
                placeholder="Describe what you want the AI to generate..."
            )

            clip_prompts = gr.Textbox(
                value="a dog, a cat, a man on a bike, a bird, a house, a car",
                label="CLIP analysis prompts",
                placeholder="Objects to detect..."
            )

            with gr.Row():
                point_x = gr.Number(value=300, label="Segment Point X")
                point_y = gr.Number(value=200, label="Segment Point Y")

            generate_btn = gr.Button("Run", variant="primary", size="lg")

        with gr.Column():
            #Results Display 
            pipeline_result = gr.Image(label="Pipeline Results", height=600)
            generated_only = gr.Image(label="Generated Image", height=300)
            analysis_text = gr.Textbox(label="Detailed Analysis", lines=20, max_lines=25)
        
    generate_btn.click(
        ultimate_pipeline,
        inputs=[input_image, generation_prompt, clip_prompts, point_x, point_y],
        outputs = [generated_only, pipeline_result, analysis_text]
    )

    gr.Markdown("---")
    gr.Markdown("### Tips for Best Results:")
    gr.Markdown("• Use clear, high-contrast images")
    gr.Markdown("• Click on the main object you want to transform")
    gr.Markdown("• Try prompts like: 'a robot version', 'made of glass', 'in anime style'")
    gr.Markdown("• Be patient - AI generation takes time!")

if __name__ =="__main__":
    print("LAUNCHING ULTIMATE AI PIPELINE")
    demo.launch(share=True, debug=True)
