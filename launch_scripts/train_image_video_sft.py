import argparse
from dataclasses import asdict, fields, replace
from os.path import join
from typing import List

from omegaconf import omegaconf, OmegaConf
import numpy as np
from olmo.data.data_loader import DatasetWithArgs, KwargsMixture, DataLoaderConfig
from olmo.data.dynamic_packer import PackingConfig
from olmo.eval.eval_utils import get_evaluation
from olmo.io import file_exists
from olmo.model_configs import VISION_BACKBONES, LLMS
from olmo.models.molmo.data_formatter import DataFormatter
from olmo.models.molmo.molmo import MolmoConfig
from olmo.models.molmo.molmo_preprocessor import MolmoPreprocessorConfig
from olmo.models.video_olmo.video_olmo import VideoOlmoConfig
from olmo.models.video_olmo.video_preprocessor import MultiModalVideoPreprocessorConfig
from olmo.nn.vision_backbone import MolmoVisionBackboneConfig
from olmo.models.temporal_video_olmo.temporal_video_olmo import TemporalVideoOlmoConfig
from olmo.nn.temporal_image_vit import TemporalVitConfig
from olmo.nn.temporal_vision_backbone import TemporalVisionBackboneConfig
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig
from olmo.preprocessing.text_preprocessor import MessageWeight
from olmo.torch_util import get_world_size
from olmo.train.optim import OptimizerConfig, OptimizerType, SchedulerConfig, SchedulerType
from olmo.train.run_trainer import run_trainer
from olmo.train.trainer_config import TrainConfig, CompilerConfig, FSDPConfig, BatchDivisor, \
    SpeedMonitorConfig, WandbConfig
from olmo.util import prepare_torchrun_environment, clean_opt, select_checkpoint

def get_training_mixture(submixture):
    datasets = []
    for task_name in submixture:
        size, weight = None, None
        if isinstance(task_name, DatasetWithArgs):
            datasets.append(task_name)
        else:
            if isinstance(task_name, tuple):
                if len(task_name) == 3:
                    task_name, size, weight = task_name
                else:
                    task_name, size = task_name
            datasets.append(DatasetWithArgs(task_name, None, size, weight))
    return datasets

IMAGE_ACADEMIC = [
    # Supervised datasets we want eval on
    "coco_2014_vqa_multi",
    "text_vqa",
    "okvqa",
    "chart_qa_weighted",
    "doc_qa",
    "info_qa",
    "ai2_diagram_v2_mix_transparent",
    "a_okvqa_mc",
    "a_okvqa_da",
    # "android_control",  # skipping since we no longer eval on it

    # Some other datasets we might want to eval on
    "science_qa_img",
    "tabwmp_da",
    "st_qa",
    "tally_qa",

    # Multi-image
    "mantis_instruct_llava_665k_multi_multi_only",
    "mantis_instruct_nlvr2_multi_only",
    "mantis_instruct_spot-the-diff_multi_only",

    ("pixmo_clocks", 250000),  # Downsample since it is huge

    # # Other synthetic data, also downsampled since they are huge
    ("dv_qa", 10000),
    ("figure_qa", 10000),
    ("plot_qa", 20000),

    # Synthetic co syn documents
    "cosyn_chart_exp",
    "cosyn_chemical_exp",
    # "cosyn_circuit_exp", # quality not good
    "cosyn_diagram_exp",
    "cosyn_document",
    # "cosyn_graphic_exp", # quality not good
    "cosyn_math_exp",
    "cosyn_music_exp",
    # "cosyn_nutrition_exp", # zero-shot evaluation dataset
    "cosyn_table_exp",
]

IMAGE_ACADEMIC_V2 = IMAGE_ACADEMIC + [
    # Removing graph and circuit here as well to be consistent
    "cosyn_multidoc_chart_exp",
    "cosyn_multidoc_chemical_exp",
    # "cosyn_multidoc_circuit_exp",
    "cosyn_multidoc_diagram_exp",
    "cosyn_multidoc_doc_exp",
    # "cosyn_multidoc_graphic_exp",
    "cosyn_multidoc_music_exp",
    "cosyn_multidoc_table_exp",
]

VIDEO_ACADEMIC = [
    "llava_video_mc_academic",  # not formatted, ignore
    "llava_video_oe_academic",  # short
    "intent_qa",                # short
    "funqa",                    # already formatted
    "cinepile",                 # already formatted
    "news_video_qa_filtered",            # short
    "road_text_vqa",            # short
    "perception_test",          # newly formatted
    "nextqa_mc",                # already formatted
    "star",                     # already formatted
    ("tgif", 60_000),           # already formatted
    "video_localized_narratives",  # short
    "clevrer",                  # already formatted
    "activitynet_all",          # short
    ("tvqa", 60_000),           # already formatted
    "coin",                     # custom
    "sportsqa_oe",              # short
    "social_iq2",               # already formatted
    "sutd_trafficqa",           # already formatted
    # ("ssv2", 60_000),           # custom
    "youcook2_all",             # custom

    ("paxion", 60_000),         # already formatted
    ("moments_in_time", 60_000),  # custom
    "how2qa",                   # already formatted
]

VIDEO_ACADEMIC_V2 = [
    # academic qa
    ("tgif", 60_000),
    ("tvqa_with_sub", 60_000),
    ("paxion", 60_000),
    "llava_video_mc_academic",
    "llava_video_oe_academic",
    "perception_test",
    "nextqa_mc",
    "news_video_qa_filtered",
    "how2qa",
    'sutd_trafficqa',
    'social_iq2',
    "sportsqa_oe",
    "cinepile_with_sub",
    "clevrer",
    "funqa",
    "star",
    "intent_qa",
    "video_localized_narratives",
    "road_text_vqa",
    "countix_oe",
    "camerabench_qa",
    "motionbench_train",

    # academic other
    # ("ssv2_qa", 60_000),
    ("moments_in_time_qa", 60_000),
    ("kinetics_qa", 60_000),
    "charades_sta_all_qa",
    "coin_all_qa",
    "youcook2_all_qa",
    "activitynet_all_qa",
    "ego4d_all",
    "epic_kitchens_qa",
    "video_localized_narratives_caption",
    "qv_highlights",

    # No captions since we put this in the `demo` group

    # our QA
    "vixmo_syn_video_capqa_v2",  # 200K general qa
    "vixmo_syn_video_capqa_with_sub_v2",  # 100K subtitle qa
]


def get_image_model(checkpoint):
    model_cfg = MolmoConfig.load(join(checkpoint, "config.yaml"), key="model")
    model_cfg.llm.residual_dropout = 0.1
    model_cfg.llm.response_residual_dropout = 0.0
    model_cfg.data_formatter.prompt_templates = "uber_model_v2"
    model_cfg.data_formatter.message_format = "qwen3"
    model_cfg.data_formatter.system_prompt = "demo_or_style_v2"
    model_cfg.data_formatter.pointing_format = "html-v1"
    model_cfg.mm_preprocessor.loss_token_weighting = "root_subsegments_root_tokens"
    model_cfg.data_formatter.p_choice_content_in_mc = 1.0
    model_cfg.vision_backbone.pooling_attention_mask = True
    model_cfg.llm.max_sequence_length = 4096*4*4
    model_cfg.vision_backbone.normalize_on_gpu = True
    return model_cfg


def get_model(checkpoint, model):
    if checkpoint == "8b":
        image_vit = VISION_BACKBONES["siglip2"]
        model_cfg = MolmoConfig(
            llm=replace(
                LLMS["qwen3_8b"],
                residual_dropout=0.0,
                response_residual_dropout=0.1,
                additional_vocab_size=128,
            ),
            vision_backbone=MolmoVisionBackboneConfig(
                vit=image_vit,
                vit_layers=[-3, -9],
                image_padding_embed=None
            ),
            data_formatter=DataFormatter(
                system_prompt='style_and_length_v2',
                message_format="qwen3",
                pointing_format="html-v1",
                always_start_with_space=False,
            ),
            mm_preprocessor=MolmoPreprocessorConfig(
                crop_mode="overlap-and-resize-c2",
                max_crops=8,
                overlap_margins=(4, 4)
            )
        )
    elif file_exists(join(checkpoint, "model.yaml")):
        model_cfg = MolmoConfig.load(join(checkpoint, "model.yaml"))
    else:
        model_cfg = MolmoConfig.load(join(checkpoint, "config.yaml"), key="model")

    video_pre_processor_cfg = MultiModalVideoPreprocessorConfig(
        use_col_tokens=False,
        max_crops=1,
        pooling_h=3,
        pooling_w=3,
        high_res_pooling_h=None,
        high_res_pooling_w=None,
        periodic_high_res_frame=None,
        time_mode="per-frame-compact",

        max_frames=64,
        time_sampling=True,
        loading_method="torchcodec_exact",
        frame_sample_mode="uniform_last_frame",
        max_fps=[2],
    )
    if isinstance(model_cfg.mm_preprocessor, MultiCropConfig):
        image_preprocessor_args = asdict(model_cfg.mm_preprocessor)
        image_preprocessor = MultiCropConfig(**{
            k.name: image_preprocessor_args[k.name] for k in
            fields(MultiCropConfig)
        })
        image_preprocessor.high_res_max_crops = 24
        image_preprocessor.p_high_res = 0
        video_pre_processor_cfg.image = image_preprocessor
    else:
        video_pre_processor_cfg.image = model_cfg.mm_preprocessor.image

    model_cfg = VideoOlmoConfig(
        llm=model_cfg.llm,
        vision_backbone=model_cfg.vision_backbone,
        data_formatter=model_cfg.data_formatter,
        mm_preprocessor=video_pre_processor_cfg,
        bi_directional_attn=model_cfg.bi_directional_attn
    )

    # Fine-tuning settings
    model_cfg.llm.residual_dropout = 0.1
    model_cfg.llm.response_residual_dropout = 0.0
    model_cfg.data_formatter.prompt_templates = "uber_model_v2"
    model_cfg.data_formatter.message_format = "qwen3"
    model_cfg.data_formatter.system_prompt = "demo_or_style_v2"
    model_cfg.data_formatter.pointing_format = "html-v2"
    model_cfg.data_formatter.p_multi_point_all_image = 0.5
    model_cfg.mm_preprocessor.loss_token_weighting = "root_subsegments_root_tokens"
    model_cfg.data_formatter.p_choice_content_in_mc = 1.0
    model_cfg.vision_backbone.pooling_attention_mask = True

    # Multi-image settings
    model_cfg.mm_preprocessor.image.max_multi_image_crops = 8
    model_cfg.mm_preprocessor.image.max_images = 5

    model_cfg.llm.max_sequence_length = 4096*4

    # Reduce shared memory requirements
    model_cfg.vision_backbone.normalize_on_gpu = True
    return model_cfg


def get_image_video_sft_training_data(name):
    if name == "all-v5-video-academic-only":
        max_text_len = 4096
        training_mixture = [
            ["video_academic", VIDEO_ACADEMIC_V2, 1.0],
        ]
    else:
        raise NotImplementedError(name)
    root_size_mixture: List[KwargsMixture] = []
    for name, submixture, rate in training_mixture:
        submixture = get_training_mixture(submixture)
        root_size_mixture.append(KwargsMixture(rate, submixture, name))
    return root_size_mixture


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Train a multitask model")
    parser.add_argument("checkpoint", help="Path to checkpoint to start from")
    parser.add_argument("mixture", default="0.0.1")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--model", default="video")
    parser.add_argument("--seq_len", type=int)
    parser.add_argument("--device_batch_size", default=2, type=int)
    parser.add_argument("--global_batch_size", default=128, type=int)
    parser.add_argument("--packing", action="store_true")
    parser.add_argument("--max_loss_examples", default=2048, type=int)
    parser.add_argument("--max_inf_eval_examples", default=1280, type=int)
    parser.add_argument("--prefetch_factor", default=4, type=int)
    parser.add_argument("--num_workers", default=6, type=int)
    parser.add_argument("--use_temporal_video_olmo", action="store_true")
    args, other_args = parser.parse_known_args()

    loss_eval_tasks, eval_tasks = [], []

    training_mixture = get_image_video_sft_training_data(args.mixture)
    seq_len = args.seq_len
    # assert seq_len is not None

    if args.checkpoint == "8b":
        checkpoint = None
        model_cfg = get_model("8b", args.model)
    else:
        checkpoint = select_checkpoint(args.checkpoint)
        model_cfg = get_model(checkpoint, args.model)
    
    model_cfg.mm_preprocessor.max_subtitle_tokens = None

    if args.use_temporal_video_olmo:
        model_cfg.vision_backbone.vit = TemporalVitConfig(**vars(model_cfg.vision_backbone.vit))
        model_cfg.vision_backbone = TemporalVisionBackboneConfig(**vars(model_cfg.vision_backbone))
        model_cfg = TemporalVideoOlmoConfig(
            llm=model_cfg.llm,
            vision_backbone=model_cfg.vision_backbone,
            data_formatter=model_cfg.data_formatter,
            mm_preprocessor=model_cfg.mm_preprocessor,
            bi_directional_attn=model_cfg.bi_directional_attn,
        )
    if args.debug:
        checkpoint = None
        model_cfg.llm.init_path = None
        model_cfg.llm.n_layers = 1
        model_cfg.vision_backbone.vit.init_path = None
        model_cfg.vision_backbone.vit.image_num_layers = 2
        model_cfg.vision_backbone.vit_layers = [-1, -2]
        args.num_workers = 2
        args.prefetch_factor = 2
    
    model_cfg.llm.max_sequence_length = 4096*4*4

    num_workers = args.num_workers
    evaluations = []
    for task in eval_tasks:
        evaluation = get_evaluation(
            task,
            None,
            device_batch_size=args.device_batch_size*2,
            max_examples=args.max_inf_eval_examples,
            num_workers=num_workers,
        )
        evaluation.data.pad = None
        evaluation.data.max_text_seq_len = 128  # Only needs to be enough for the question
        evaluation.data.persistent_workers = True
        evaluation.data.prefetch_factor = args.prefetch_factor
        evaluations.append(evaluation)

    loss_evaluations = []
    for task in loss_eval_tasks:
        evaluation = get_evaluation(
            task,
            seq_len=seq_len,
            for_inference=False,
            device_batch_size=args.device_batch_size*2,
            max_examples=args.max_loss_examples,
            num_workers=num_workers,
            response_logits_only=True
        )
        evaluation.data.max_text_seq_len = None
        evaluation.data.pad = "to_max"
        evaluation.data.persistent_workers = True
        evaluation.data.prefetch_factor = args.prefetch_factor
        loss_evaluations.append(evaluation)

    log_interval = 1 if args.debug else 20
    cfg = TrainConfig(
        run_name="multitask_train",
        save_folder=omegaconf.MISSING,
        seed=6198,
        dry_run=False,

        wandb=None if args.debug else WandbConfig(
            name="${run_name}",
            project="${oc.env:WANDB_PROJECT}",
            group=None,
            entity="${oc.env:WANDB_ENTITY}",
            log_interval=log_interval,
            allow_resume=True,
            finish_on_sigterm=True
        ),
        compile=CompilerConfig(mode="default", dynamic=False),
        fused_loss=False,
        allow_resume=True,
        model=model_cfg,
        save_overwrite=True,
        data=DataLoaderConfig(
            kwargs_mixture=training_mixture,
            shuffle=True,
            split="train",
            drop_last=True,
            sequence_length=seq_len,
            max_text_seq_len=None,
            num_workers=num_workers,
            pad="to_max",
            pin_memory=True,
            prefetch_factor=args.prefetch_factor,
            seed=50189,
            packing=PackingConfig(buffer_size=48, image_weight=30, shortcut_max_len_images=False) if args.packing else None
        ),
        ft_connector=True,
        ft_llm=not args.debug,
        ft_vit=not args.debug,
        optimizer=OptimizerConfig(
            name=OptimizerType.adamw,
            connector_learning_rate=5e-6,
            vit_learning_rate=5e-6,
            llm_learning_rate=1e-5,
            connector_weight_decay=0.0,
            vit_weight_decay=0.0,
            llm_weight_decay=0.0,
            temporal_token_scorer_weight_decay=0.0,
            connector_betas=[0.9, 0.95],
            vit_betas=[0.9, 0.95],
            llm_betas=[0.9, 0.95],
            connector_eps=1e-6,
            vit_eps=1e-6,
            llm_eps=1e-6,
        ),
        scheduler=SchedulerConfig(
            name=SchedulerType.multimodal,
            connector_t_warmup=200,
            vit_t_warmup=200,
            llm_t_warmup=200,
            alpha_f=0.1,
            warmup_min_lr=0.0
        ),
        fsdp=FSDPConfig(fsdp2=True),
        load_path=None,
        initial_model_checkpoint=checkpoint,
        save_interval=2000,
        save_num_checkpoints_to_keep=1,
        global_train_batch_size=2*get_world_size() if args.debug else args.global_batch_size,
        device_train_microbatch_size=args.device_batch_size,
        time_limit=None,
        max_duration=24000,
        stop_at="${max_duration}",
        max_grad_norm=1,
        batch_divisor=BatchDivisor.global_batch,
        precision="amp_bf16",
        console_log_interval=log_interval,
        compile_loss=True,
        speed_monitor=SpeedMonitorConfig(window_size=20),
        softmax_auxiliary_loss=True,
        softmax_auxiliary_loss_scale=1e-4,
        inf_evaluators=evaluations,
        evaluators=loss_evaluations,
        inf_eval_interval=2000,
        eval_interval=2000,
        save_final_unsharded_checkpoint=False,
        save_final_optim=False,
        response_logits_only=True
    )

    conf = OmegaConf.create(cfg)
    conf.merge_with_dotlist([clean_opt(arg) for arg in other_args])
    conf = OmegaConf.to_object(conf)
    run_trainer(conf)


if __name__ == '__main__':
    main()