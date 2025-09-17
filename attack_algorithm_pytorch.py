import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import numpy as np
import io

@st.cache_resource
def load_model():
    """Loads a pre-trained ResNet50 model from torchvision."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.eval()
    return model

def preprocess(img):
    """Preprocesses an image for a ResNet50 model in PyTorch."""
    # Corrected preprocessing to match the original Keras behavior (resize without cropping)
    preprocess_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = preprocess_transform(img).unsqueeze(0)
    return img_tensor

def postprocess_for_display(tensor_image):
    """Converts a PyTorch tensor back to a PIL image for display."""
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    img = inv_normalize(tensor_image.squeeze(0))
    img = img.permute(1, 2, 0).detach().cpu().numpy()
    img = np.clip(img * 255., 0, 255).astype(np.uint8)
    return Image.fromarray(img)

def get_diff(sample_1, sample_2):
    """Calculates the Euclidean distance between two tensors."""
    diff = torch.linalg.norm(sample_1 - sample_2, dim=(2, 3))
    return diff.mean().item()

def orthogonal_perturbation(delta, prev_sample, target_sample):
    """Generates an orthogonal perturbation using PyTorch tensors."""
    perturb = torch.randn_like(prev_sample)
    perturb = perturb / torch.linalg.norm(perturb)
    perturb *= delta * get_diff(target_sample, prev_sample)
    diff = (target_sample - prev_sample)
    diff /= torch.linalg.norm(diff)
    
    perturb -= torch.dot(perturb.flatten(), diff.flatten()) * diff
    
    return perturb

def forward_perturbation(epsilon, prev_sample, target_sample):
    """Generates a forward perturbation using PyTorch tensors."""
    perturb = (target_sample - prev_sample)
    perturb /= torch.linalg.norm(perturb)
    perturb *= epsilon
    return perturb

def get_sc_img(option, original_image=None):
    """Generates an image based on the selected option."""
    height, width = 224, 224

    if option == "Noise":
        try:
            img = Image.open('noise.png').resize((height, width))
            return img
        except FileNotFoundError:
            st.error("'noise.png' not found. Please add it to the same folder. Using blue as default.")
            option = "Blue"
    
    if option == "Mean":
        if original_image:
            image_array = np.array(original_image)
            mean_r = int(np.mean(image_array[:, :, 0]))
            mean_g = int(np.mean(image_array[:, :, 1]))
            mean_b = int(np.mean(image_array[:, :, 2]))
            return Image.new('RGB', (width, height), (mean_r, mean_g, mean_b))
        else:
            st.error("Original image is needed to calculate mean. Using blue as default.")
            option = "Blue"

    if option == "Red":
        red, green, blue = 255, 0, 0
    elif option == "Green":
        red, green, blue = 0, 255, 0
    else:  # "Blue" or default
        red, green, blue = 0, 0, 255
    
    return Image.new('RGB', (width, height), (red, green, blue))


def run_attack(original_image_pil, max_steps, color, progress_bar, adversarial_placeholder, download_placeholder, caption_placeholder):
    """Executes the non-target boundary attack with PyTorch."""
    classifier = load_model()
    
    initial_sample_pil = original_image_pil.resize((224, 224))
    initial_sample = preprocess(initial_sample_pil)
    
    target_sample_pil = get_sc_img(color, initial_sample_pil).resize((224, 224))
    target_sample = preprocess(target_sample_pil)
    
    with torch.no_grad():
        initial_prediction = classifier(initial_sample)
        attack_class = torch.argmax(initial_prediction).item()
    
    adversarial_sample = initial_sample.clone()
    
    epsilon = 0.02
    delta = 0.1

    # Move first step to the boundary
    while True:
        with torch.no_grad():
            trial_sample = adversarial_sample + forward_perturbation(epsilon * get_diff(adversarial_sample, target_sample), adversarial_sample, target_sample)
            prediction = classifier(trial_sample)
            if torch.argmax(prediction).item() == attack_class:
                epsilon /= 0.9
            else:
                adversarial_sample = trial_sample
                break
            if epsilon > 100:
                 st.error("Could not find the decision boundary with this option.")
                 return postprocess_for_display(initial_sample)

    with torch.no_grad():
        target_class = torch.argmax(classifier(adversarial_sample)).item()

    # Main attack loop
    for n_steps in range(max_steps):

        for _ in range(10):
            with torch.no_grad():
                trial_samples = [adversarial_sample + orthogonal_perturbation(delta, adversarial_sample, initial_sample) for _ in range(10)]
                predictions = torch.argmax(classifier(torch.cat(trial_samples)), dim=1)
                
                d_score = torch.mean((predictions == target_class).float()).item()
                
                if d_score > 0.0:
                    if d_score < 0.3: delta *= 0.9
                    elif d_score > 0.7: delta /= 0.9
                    
                    success_index = (predictions == target_class).nonzero(as_tuple=True)[0][0]
                    adversarial_sample = trial_samples[success_index]
                    break 
                else:
                    delta *= 0.9
        for _ in range(10):
            with torch.no_grad():
                trial_sample = adversarial_sample + forward_perturbation(epsilon * get_diff(adversarial_sample, initial_sample), adversarial_sample, initial_sample)
                prediction = classifier(trial_sample)
                if torch.argmax(prediction).item() == target_class:
                    adversarial_sample = trial_sample
                    epsilon /= 0.5
                    break
                else:
                    epsilon *= 0.5

        # Update GUI
        current_step = n_steps + 1
        progress_bar.progress(current_step / max_steps, text=f"Step {current_step}/{max_steps}")
        if current_step == 1 or current_step % 10 == 0 or current_step == max_steps:
            current_adv_pil = postprocess_for_display(adversarial_sample)
            mse = get_diff(initial_sample, adversarial_sample)
            adversarial_placeholder.image(current_adv_pil, caption=f"Adversarial (Step {current_step}) | MSE: {mse:.4f}", use_container_width=True)

            buf = io.BytesIO()
            current_adv_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()
            download_placeholder.download_button(
                label=f"Download (Step {current_step})",
                data=byte_im,
                file_name=f"adversarial_step_{current_step}.png",
                mime="image/png",
                key=f"download_step_{current_step}"
            )
            caption_placeholder.caption("Note: Downloading will stop the attack process.")
    
    progress_bar.empty()
    final_image = postprocess_for_display(adversarial_sample)
    final_mse = get_diff(initial_sample, adversarial_sample)
    adversarial_placeholder.image(final_image, caption=f"Final Adversarial | MSE: {final_mse:.4f}", use_container_width=True)
    
    buf = io.BytesIO()
    final_image.save(buf, format="PNG")
    byte_im = buf.getvalue()
    download_placeholder.download_button(
        label="Download Final Image",
        data=byte_im,
        file_name="adversarial_final.png",
        mime="image/png",
        key="download_final"
    )
    caption_placeholder.empty()

    return final_image