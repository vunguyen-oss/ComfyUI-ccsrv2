import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F
from torchvision import transforms
import comfy.model_management as mm
from diffusers import (
    AutoencoderKL,
    UniPCMultistepScheduler,
    DPMSolverMultistepScheduler,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
from .pipelines.pipeline_ccsr import StableDiffusionControlNetPipeline
from .myutils.wavelet_color_fix import wavelet_color_fix, adain_color_fix
from .models.controlnet import ControlNetModel
from folder_paths import models_dir

class CCSRNode:
    def __init__(self):
        self.download_path = os.path.join(models_dir, "ccsr")
        self.pipeline = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pretrained_model_path": ("STRING", {"default": "stable-diffusion-2-1-base"}),
                "controlnet_model_path": ("STRING", {"default": "controlnet"}),
                "vae_model_path": ("STRING", {"default": "vae"}),
                "sample_method": (["ddpm", "unipcmultistep", "dpmmultistep"], {"default": "ddpm"}),
                "num_inference_steps": ("INT", {"default": 6, "min": 1, "max": 100}),
                "t_max": ("FLOAT", {"default": 0.6667, "min": 0.0, "max": 1.0}),
                "t_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0}),
                "start_point": (["lr", "noise"], {"default": "lr"}),
                "start_steps": ("INT", {"default": 999, "min": 0}),
                "process_size": ("INT", {"default": 512, "min": 64}),
                "guidance_scale": ("FLOAT", {"default": 4.5, "min": 0.0}),
                "upscale": ("INT", {"default": 4, "min": 1}),
                "align_method": (["wavelet", "adain", "nofix"], {"default": "adain"}),
                "added_prompt": ("STRING", {"default": "clean, high-resolution, 8k"}),
                "negative_prompt": ("STRING", {"default": "blurry, dotted, noise, raster lines, unclear, lowres, over-smoothed"}),
            },
            "optional": {
                "tile_diffusion": ("BOOLEAN", {"default": True}),
                "tile_diffusion_size": ("INT", {"default": 512, "min": 64}),
                "tile_diffusion_stride": ("INT", {"default": 256, "min": 32}),
                "tile_vae": ("BOOLEAN", {"default": True}),
                "vae_decoder_tile_size": ("INT", {"default": 224, "min": 64}),
                "vae_encoder_tile_size": ("INT", {"default": 1024, "min": 64}),
                "use_vae_encode_condition": ("BOOLEAN", {"default": True}),
                "skip_smaller_than": ("INT", {"default": 0, "min": 0}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "image/upscaling"

    def load_ccsr_models(self, pretrained_model_path, controlnet_model_path, vae_model_path, sample_method):
        pretrained_path = os.path.join(self.download_path, pretrained_model_path)
        controlnet_path = os.path.join(self.download_path, controlnet_model_path)
        vae_subfolder = "vae"
        if not vae_model_path or vae_model_path == pretrained_model_path:
            vae_path = pretrained_path
        elif os.path.isdir(os.path.join(self.download_path, vae_model_path, "vae")):
            vae_path = os.path.join(self.download_path, vae_model_path)
        else:
            vae_path = os.path.join(self.download_path, vae_model_path)
            vae_subfolder = None

        device = mm.get_torch_device()
        dtype = torch.float16 if mm.should_use_fp16() else torch.float32
        
        scheduler_mapping = {
            'unipcmultistep': UniPCMultistepScheduler,
            'ddpm': DDPMScheduler,
            'dpmmultistep': DPMSolverMultistepScheduler,
        }
        try:
            scheduler_cls = scheduler_mapping[sample_method]
        except KeyError:
            raise ValueError(f"Invalid sample_method: {sample_method}")
        scheduler = scheduler_cls.from_pretrained(pretrained_path, subfolder="scheduler")

        def load_model_component(cls, path, subfolder, model_dtype):
            try:
                model = cls.from_pretrained(path, subfolder=subfolder, torch_dtype=model_dtype)
                model = model.to(device)
                model.eval()
                return model
            except Exception as e:
                print(f"Error loading {cls.__name__} from {os.path.join(path, subfolder)}: {e}")
                raise e

        text_encoder = load_model_component(CLIPTextModel, pretrained_path, "text_encoder", dtype)
        tokenizer = CLIPTokenizer.from_pretrained(pretrained_path, subfolder="tokenizer")
        try:
            feature_extractor_path = os.path.join(pretrained_path, "feature_extractor")
            if not os.path.isdir(feature_extractor_path):
                feature_extractor_path = os.path.join(pretrained_path, "image_encoder")
            feature_extractor = CLIPImageProcessor.from_pretrained(feature_extractor_path)
        except OSError:
            print(f"Warning: Could not load CLIPImageProcessor from {feature_extractor_path}. Safety checker/some features might be unavailable.")
            feature_extractor = None

        unet = load_model_component(UNet2DConditionModel, pretrained_path, "unet", dtype)
        controlnet = load_model_component(ControlNetModel, controlnet_path, "controlnet", dtype)
        
        vae = load_model_component(AutoencoderKL, vae_path, vae_subfolder, dtype)
        
        return {
            "vae": vae,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "feature_extractor": feature_extractor,
            "unet": unet,
            "controlnet": controlnet,
            "scheduler": scheduler,
            "dtype": dtype,
        }

    def process(self, image, **kwargs):
        img_pil = None
        if isinstance(image, torch.Tensor):
            if image.ndim == 4:
                img_tensor_chw = image[0].permute(2, 0, 1).contiguous()
                img_pil = F.to_pil_image(img_tensor_chw.cpu())
            else:
                print("Warning: Input image tensor has unexpected dimensions.")
                return (image,)
        elif isinstance(image, Image.Image):
            img_pil = image
        else:
            print("Warning: Input image type not recognized.")
            return (image,)

        skip_smaller_than = kwargs.get("skip_smaller_than", 0)
        if skip_smaller_than > 0:
            width, height = img_pil.size
            if width < skip_smaller_than or height < skip_smaller_than:
                print(f"Skipping image size {width}x{height} (smaller than {skip_smaller_than})")
                return (image,)

        try:
            model_components = self.load_ccsr_models(
                kwargs['pretrained_model_path'],
                kwargs['controlnet_model_path'],
                kwargs['vae_model_path'],
                kwargs['sample_method']
            )
        except Exception as e:
            print(f"Error loading models: {e}")
            raise e

        pipeline = StableDiffusionControlNetPipeline(
            vae=model_components["vae"],
            text_encoder=model_components["text_encoder"],
            tokenizer=model_components["tokenizer"],
            feature_extractor=model_components["feature_extractor"],
            unet=model_components["unet"],
            controlnet=model_components["controlnet"],
            scheduler=model_components["scheduler"],
            safety_checker=None,
            requires_safety_checker=False,
        )

        if kwargs.get("tile_vae", True):
            pipeline._init_tiled_vae(
                encoder_tile_size=kwargs.get("vae_encoder_tile_size", 1024),
                decoder_tile_size=kwargs.get("vae_decoder_tile_size", 224)
            )

        width, height = img_pil.size
        target_width = (width * kwargs["upscale"])
        target_height = (height * kwargs["upscale"])
        target_width = (target_width // 8) * 8
        target_height = (target_height // 8) * 8
        
        if target_width == 0 or target_height == 0:
            print(f"Warning: Calculated target size is zero ({target_width}x{target_height}). Skipping upscale.")
            return (image,)

        validation_image = img_pil.resize((target_width, target_height), Image.LANCZOS)

        pipeline_args = {
            "prompt": kwargs["added_prompt"],
            "image": validation_image,
            "control_image": validation_image,
            "num_inference_steps": kwargs["num_inference_steps"],
            "height": validation_image.size[1],
            "width": validation_image.size[0],
            "guidance_scale": kwargs["guidance_scale"],
            "negative_prompt": kwargs["negative_prompt"],
            "generator": torch.Generator(device=mm.get_torch_device()).manual_seed(0),
            "t_max": kwargs["t_max"],
            "t_min": kwargs["t_min"],
            "tile_diffusion": kwargs.get("tile_diffusion", True),
            "tile_size": kwargs.get("tile_diffusion_size", 512),
            "tile_stride": kwargs.get("tile_diffusion_stride", 256),
            "start_steps": kwargs["start_steps"],
            "start_point": kwargs["start_point"],
            "use_vae_encode_condition": kwargs.get("use_vae_encode_condition", True),
            "output_type": "pil",
        }

        try:
            inference_time, output_image = pipeline(
                kwargs["t_max"],
                kwargs["t_min"],
                kwargs.get("tile_diffusion", True),
                kwargs.get("tile_diffusion_size", 512),
                kwargs.get("tile_diffusion_stride", 256),
                kwargs["added_prompt"],
                validation_image,
                num_inference_steps=kwargs["num_inference_steps"],
                height=validation_image.size[1],
                width=validation_image.size[0],
                guidance_scale=kwargs["guidance_scale"],
                negative_prompt=kwargs["negative_prompt"],
                start_steps=kwargs["start_steps"],
                start_point=kwargs["start_point"],
                use_vae_encode_condition=kwargs.get("use_vae_encode_condition", True),
            )
            output_image = output_image.images[0]

        finally:
            pass

        if kwargs["align_method"] != "nofix":
            fix_func = wavelet_color_fix if kwargs["align_method"] == "wavelet" else adain_color_fix
            output_image = fix_func(output_image, validation_image)

        output_tensor = F.to_tensor(output_image)
        output_tensor = output_tensor.unsqueeze(0)
        output_tensor = output_tensor.permute(0, 2, 3, 1).contiguous()

        return (output_tensor,)

NODE_CLASS_MAPPINGS = {
    "CCSRUpscale": CCSRNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CCSRUpscale": "CCSR Upscale"
} 