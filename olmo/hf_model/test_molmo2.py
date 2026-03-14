import argparse
from PIL import Image
import requests

import torch

from transformers import AutoProcessor, AutoModelForImageTextToText

try:
    from molmo_utils import process_vision_info
except ImportError:
    # raise ImportError("molmo_utils not found. Please install it with `pip install molmo-utils`.")
    pass


video_path = "http://s2-11508.kwimgs.com/kos/nlav11508/MLLM/videos_caption/98312843263.mp4"


def main():
    parser = argparse.ArgumentParser(
        description="Test Molmo2 HF-compatible model."
    )
    parser.add_argument("checkpoint_dir", help="Location of Molmo2 checkpoint.")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(
        args.checkpoint_dir,
        trust_remote_code=True,
        dtype="auto",
        device_map="auto",
        padding_side="left",
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint_dir,
        trust_remote_code=True,
        dtype="auto",
        device_map="auto",
    )

    single_image_messages = [
        {
            "role": "user",
            "content": [
                dict(type="text", text="Describe this image."),
                dict(type="image", image=Image.open(requests.get("https://picsum.photos/id/237/536/354", stream=True).raw)),
            ]
        }
    ]

    multi_image_messages = [
        {
            "role": "user",
            "content": [
                dict(type="text", text="Compare these images."),
                dict(type="image", image=Image.open(requests.get("https://picsum.photos/id/237/536/354", stream=True).raw)),
                dict(type="image", image=Image.open(requests.get("https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/cherry_blossom.jpg", stream=True).raw)),
            ],
        }
    ]

    video_messages = [
        {
            "role": "user",
            "content": [
                dict(type="text", text="How's the weather in this video?"),
                dict(type="video", video=video_path),
            ]
        }
    ]
    
    if getattr(processor, "image_processor", None) is not None:
        hf_single_image_inputs, _, _ = process_vision_info(single_image_messages)
        hf_single_image_text = processor.apply_chat_template(single_image_messages, tokenize=False, add_generation_prompt=True)

        single_image_inputs = processor(
            images=hf_single_image_inputs,
            text=hf_single_image_text,
            padding=True,
            return_tensors="pt",
        )

        single_image_hf_inputs = processor.apply_chat_template(
            single_image_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
        )

        import pdb; pdb.set_trace()

        def cast_float_dtype(t: torch.Tensor):
            if torch.is_floating_point(t):
                t = t.to(torch.bfloat16)
            return t
        
        single_image_inputs = {k: cast_float_dtype(v.to(model.device)) for k, v in single_image_inputs.items()}

        with torch.inference_mode():
            single_image_generated_ids = model.generate(**single_image_inputs, max_new_tokens=448)
        single_image_generated_tokens = single_image_generated_ids[:, single_image_inputs['input_ids'].size(1):]
        single_image_generated_text = processor.post_process_image_text_to_text(single_image_generated_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        print(single_image_generated_text)

        hf_multi_image_inputs, _, _ = process_vision_info(multi_image_messages)
        hf_multi_image_text = processor.apply_chat_template(multi_image_messages, tokenize=False, add_generation_prompt=True)

        multi_image_inputs = processor(
            images=hf_multi_image_inputs,
            text=hf_multi_image_text,
            padding=True,
            return_tensors="pt",
        )

        multi_image_hf_inputs = processor.apply_chat_template(
            multi_image_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
        )

        pdb.set_trace()

        multi_image_inputs = {k: cast_float_dtype(v.to(model.device)) for k, v in multi_image_inputs.items()}

        with torch.inference_mode():
            multi_image_generated_ids = model.generate(**multi_image_inputs, max_new_tokens=448)
        multi_image_generated_tokens = multi_image_generated_ids[:, multi_image_inputs['input_ids'].size(1):]
        multi_image_generated_text = processor.post_process_image_text_to_text(multi_image_generated_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        print(multi_image_generated_text)
    
    if getattr(processor, "video_processor", None) is not None:
        _, hf_video_inputs, video_kwargs = process_vision_info(video_messages)
        hf_video_text = processor.apply_chat_template(video_messages, tokenize=False, add_generation_prompt=True)

        hf_video_inputs, hf_video_metadata = zip(*hf_video_inputs)
        hf_video_inputs, hf_video_metadata = list(hf_video_inputs), list(hf_video_metadata)

        video_inputs = processor(
            videos=hf_video_inputs,
            video_metadata=hf_video_metadata,
            text=hf_video_text,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )

        video_hf_inputs = processor.apply_chat_template(
            video_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
        )

        import pdb; pdb.set_trace()

        def cast_float_dtype(t: torch.Tensor):
            if torch.is_floating_point(t):
                t = t.to(torch.bfloat16)
            return t
        
        video_inputs = {k: cast_float_dtype(v.to(model.device)) for k, v in video_inputs.items()}

        with torch.inference_mode():
            video_generated_ids = model.generate(**video_inputs, max_new_tokens=2048)
        video_generated_tokens = video_generated_ids[:, video_inputs['input_ids'].size(1):]
        video_generated_text = processor.post_process_image_text_to_text(video_generated_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        print(video_generated_text)
    
    pdb.set_trace()


if __name__ == "__main__":
    main()