import math
import logging
from dataclasses import field, dataclass
from typing import ClassVar, Optional, Sequence, Tuple, Iterator, List

import torch

from olmo.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from olmo.models.model import OLMoOutput
from olmo.models.video_olmo.video_olmo import VideoOlmo, VideoOlmoConfig
from olmo.models.video_olmo.video_preprocessor import VideoPreprocessor
from olmo.nn.temporal_vision_backbone import TemporalVisionBackbone, TemporalVisionBackboneConfig
from olmo.preprocessing.multimodal_preprocessor import MultimodalTypes, ExamplePreprocessor
from olmo.torch_util import get_global_rank

log = logging.getLogger(__name__)


@dataclass
class TemporalVideoOlmoConfig(VideoOlmoConfig):
    """VideoOlmo model configuration"""
    _model_name: ClassVar[str] = "temporal_video_olmo"

    @classmethod
    def get_default_model_name(cls):
        return "temporal_video_olmo"

    vision_backbone: Optional[TemporalVisionBackboneConfig] = field(default_factory=TemporalVisionBackboneConfig)
    """Vision embedding module to get image features"""

    def build_preprocessor(
        self,
        for_inference,
        is_training=True,
        text_seq_len: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        include_image=False
    ) -> VideoPreprocessor:
        """
        Build a preprocessor that converts 'raw' image/text data from various tasks into tensors
        inputs/targets that can be passed to the model's forward/generate methods
        """
        preprocessor = self.mm_preprocessor.build(
            self.build_tokenizer(),
            self.vision_backbone.build_preprocessor(),
            text_seq_len,
            max_seq_len
        )
        preprocessor.include_image_metadata = True
        return ExamplePreprocessor(
            self.data_formatter,
            preprocessor,
            for_inference=for_inference,
            is_training=is_training,
            include_image=include_image
        )

    def build_model(self, device=None):
        return TemporalVideoOlmo(self, device)


class TemporalVideoOlmo(VideoOlmo):
    """TemporalVideoOlmo model"""

    # for type linting only
    def __init__(self, config: TemporalVideoOlmoConfig, device=None):
        super().__init__(config, device)
        self.__cache = self._VideoOlmo__cache  # to access the parent private cache
        self.config: TemporalVideoOlmoConfig
        self.vision_backbone: TemporalVisionBackbone

    def get_vit_parameters(self) -> Iterator[torch.Tensor]:
        if self.vision_backbone is None:
            return []
        else:
            vit_params = self.vision_backbone.image_vit.parameters()
            exclude_params = set(self.get_temporal_token_scorer_parameters())
            params = (p for p in vit_params if p not in exclude_params)
            return params
    
    def get_temporal_token_scorer_parameters(self) -> Iterator[torch.Tensor]:
        if self.vision_backbone is None or not self.config.vision_backbone.vit.prune or self.config.vision_backbone.vit.prune_method != "scorer":
            return []
        else:
            return self.vision_backbone.image_vit.transformer.temporal_token_scorer.parameters()

    def forward(
        self,
        input_ids: torch.LongTensor,
        input_embeddings: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        response_mask: Optional[torch.Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,

        # Image data
        images: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        token_pooling: Optional[torch.Tensor] = None,
        low_res_token_pooling: Optional[torch.Tensor] = None,
        num_images: Optional[torch.Tensor] = None,
        multimodal_type: Optional[torch.Tensor] = None,
        num_image_starts: Optional[torch.Tensor] = None,

        response_logits_only: bool = False,
        past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        last_logits_only: bool = False,
        output_hidden_states: Optional[bool] = None,
        append_last_valid_logits: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> OLMoOutput:
        """
        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param input_embeddings: A tensor of shape `(batch_size, seq_len, d_model)` with input
            embeddings. When provided, it is treated as the output of the input embedding layer.
        :param attention_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            which input IDs are masked. A `1` value in the mask means that
            the corresponding input ID should *not* be ignored. A `0` means
            that the corresponding input ID is masked.

            This has the same meaning as the `attention_mask` in HuggingFace's `transformers`
            library.
        :param attention_bias: A tensor of shape `(batch_size, 1, seq_len, seq_len)`,
            `(1, 1, seq_len, seq_len)`, or `(seq_len, seq_len)`. This is used
            to introduce causal or other biases.

            If the tensor is a bool or byte tensor, a `True` or `1` at `attention_bias[:, :, i, j]`
            indicates that the i-th element in the sequence is allowed to attend to the j-th
            element in the sequence.

            If the tensor is a float tensor, it will just be added to the attention
            scores before the softmax.

            The default is causal, which corresponds to a lower-diagonal byte matrix of ones.
        :param response_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            the response mask. A `1` value in the mask means that the corresponding token
            is a response token. A `0` means that the corresponding token is not
            a response token.
        :param past_key_values: Pre-computed keys and values for each attention block.
            Can be used to speed up sequential decoding. The `input_ids` which have
            their past given to this model should not be passed as `input_ids` as they have already been computed.
        :param use_cache: If `True`, return key and value tensors for each block.
        :param last_logits_only: If `True`, only compute the logits for the last token of each sequence.
            This can speed up decoding when you only care about the next token.
        """
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False

        if past_key_values:
            assert len(past_key_values) == self.config.llm.n_layers

        has_image = images is not None
        enable_cp = (self._cp_load_balancer is not None) and (
            not use_cache
        )  # don't use cp at inference with kv caching

        assert not (
            has_image and input_embeddings is not None
        ), "Cannot provide both images and input embeddings."
        assert not (
            has_image and past_key_values is not None
        ), "Cached key and values should not be used with images."

        batch_size, seq_len = input_ids.size() if input_embeddings is None else input_embeddings.size()[:2]
        dev = input_ids.device
        if past_key_values is None:
            past_length = 0
        else:
            past_length = past_key_values[0][0].size(-2)

        # Build position_ids and attention_mask if needed
        if input_ids is not None:
            if attention_mask is None:
                attention_mask = input_ids != -1
            input_ids = input_ids * (input_ids != -1).to(input_ids.dtype)
            if position_ids is None:
                if subsegment_ids is not None:
                    raise ValueError(f"Positioned ids must be given if using subsegment_ids")
                position_ids = torch.clamp(
                    torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1,
                    min=0,
                    ).broadcast_to((batch_size, attention_mask.shape[-1]))
        else:
            assert attention_mask is not None
            assert position_ids is not None

        # Transform the attention mask into a 3D tensor
        attention_mask_len = past_length + seq_len  # mask should include the K/V cache
        if len(attention_mask.shape) == 2:
            attention_mask = attention_mask[:, :attention_mask_len]
            attention_mask = attention_mask[:, None, :]
        assert attention_mask.shape[-1] == attention_mask_len

        # Build casual mask
        if "casual_mask" not in self.__cache or self.__cache["casual_mask"].shape[-1] < attention_mask_len:
            self.__cache["casual_mask"] = torch.tril(torch.ones(
                attention_mask_len, attention_mask_len,device=dev, dtype=torch.bool))[None, :, :]
        casual_mask = self.__cache["casual_mask"].to(dev)[:, :attention_mask_len, :attention_mask_len]

        deepstack_image_features: Optional[List[List[torch.Tensor]]] = None
        deepstack_masks: Optional[List[torch.Tensor]] = None
        image_pos_masks: Optional[List[torch.Tensor]] = None
        prunable_valid_mask, full_valid_mask, aux_loss, scores, new_batch_size = None, None, None, None, torch.tensor([0], device=input_ids.device)
        if images is not None:
            if low_res_token_pooling is None:
                pooling_to_feed = token_pooling
            else:
                pooling_to_feed = [low_res_token_pooling, token_pooling]
            
            image_features, aux_loss, prunable_valid_mask, full_valid_mask, scores, new_batch_size = self.vision_backbone(images, image_masks, pooling_to_feed, num_images, multimodal_type, enable_cp=enable_cp)

            # rearrange the image patch token locations in input_ids to match valid_mask
            if prunable_valid_mask is not None:
                input_ids = input_ids.view(-1)
                is_image_start = (input_ids == self._image_start_token_id)
                is_low_res_start = (input_ids == self._low_res_image_start)
                is_frame_start = (input_ids == self._frame_start)
                is_image_end = (input_ids == self._image_end_token_id)
                is_frame_end = (input_ids == self._frame_end)

                im_start_positions = is_image_start | is_low_res_start | is_frame_start
                im_end_positions = is_image_end | is_frame_end
                prunable_valid_mask = prunable_valid_mask.reshape(-1, 81)
                side = int(math.sqrt(prunable_valid_mask.shape[-1]))
                num_valid_patches = prunable_valid_mask.sum(dim=1)
                
                prunable_image_start_mask = multimodal_type.view(-1).repeat_interleave(num_image_starts.view(-1).clip(0)) == MultimodalTypes.VIDEO

                # For each image, we need: im_start + num_valid_patches + im_end
                # Total tokens per image: num_valid_patches + 2
                tokens_per_image = num_valid_patches + 2
                # we record timestamp of frame before each <im_start> so we need to take that into account
                im_start_positions_idx = im_start_positions.nonzero().flatten()[prunable_image_start_mask]
                first_start_pos = im_start_positions_idx[0]
                im_start_positions_idx_2 = im_start_positions_idx[1:]
                im_end_positions_idx = im_end_positions.nonzero().flatten()[prunable_image_start_mask]
                im_end_positions_idx_2 = im_end_positions_idx[:-1]
                num_in_between = im_start_positions_idx_2 - im_end_positions_idx_2 - 1
                tokens_per_image += torch.cat((num_in_between, torch.tensor([0], device=input_ids.device)))

                if self.config.mm_preprocessor.use_col_tokens:
                    tokens_per_image += side

                # Calculate cumulative positions for each image block
                cumulative_tokens = tokens_per_image.cumsum(dim=0)

                # Start positions: beginning of each image block (accounting for previous images)
                # First image starts at original position, subsequent ones follow consecutively
                
                im_start_should_be_indices = torch.cat([
                    torch.tensor([first_start_pos], device=input_ids.device),
                    first_start_pos + cumulative_tokens[:-1]
                ])
                # End positions: start + valid patches + 1
                im_end_should_be_indices = im_start_should_be_indices + num_valid_patches + 1

                if self.config.mm_preprocessor.use_col_tokens:
                    valid_mask_per_row = prunable_valid_mask.reshape(-1, side, side)
                    num_patches_per_row = valid_mask_per_row.sum(dim=-1)
                    cumulative_per_row_by_frame = num_patches_per_row.cumsum(dim=-1).flatten()
                    im_col_should_be_indices = im_start_should_be_indices.repeat_interleave(side) + cumulative_per_row_by_frame + torch.arange(1, side + 1, device=input_ids.device).repeat(len(im_start_should_be_indices))
                    im_end_should_be_indices += side

                assert input_ids[im_end_should_be_indices[-1]] == self._frame_end if self.config.mm_preprocessor.use_frame_special_tokens else self._image_end_token_id, "Image end token position calculation is incorrect."

                first_im_start_position = im_start_should_be_indices[0]
                last_im_end_position = im_end_should_be_indices[-1]
                new_input_ids = input_ids.clone()
                new_input_ids[first_im_start_position+1:last_im_end_position] = -2
                new_input_ids[im_start_should_be_indices] = self._frame_start if self.config.mm_preprocessor.use_frame_special_tokens else self._image_start_token_id
                new_input_ids[im_end_should_be_indices] = self._frame_end if self.config.mm_preprocessor.use_frame_special_tokens else self._image_end_token_id
                if self.config.mm_preprocessor.use_col_tokens:
                    new_input_ids[im_col_should_be_indices] = self._image_col_token_id
                # Create a mask for the range between start and end indices for each batch element
                position_indices = torch.arange(new_input_ids.shape[0], device=new_input_ids.device)

                # Create a mask for positions that should be set to _image_high_res_id
                mask = (position_indices.unsqueeze(0) > im_start_should_be_indices.unsqueeze(1)) & \
                        (position_indices.unsqueeze(0) < im_end_should_be_indices.unsqueeze(1))

                # Define the condition for high-res patches:
                # 1. Inside any image's start/end boundary (mask.any(0))
                # 2. AND NOT a column token (which is already placed)
                is_high_res_position = mask.any(0) & (new_input_ids != self._image_col_token_id)

                # Apply the condition:
                # Where the condition is True, use _image_high_res_id,
                # otherwise, keep the existing value in new_input_ids.
                new_input_ids = torch.where(is_high_res_position, self._image_high_res_id, new_input_ids)
                
                # put everything in between video patches (such as time delta) or image patches back
                mask_for_old = (position_indices.unsqueeze(0) >= im_start_positions_idx.unsqueeze(1)) & \
                               (position_indices.unsqueeze(0) <= im_end_positions_idx.unsqueeze(1))
                mask_for_old = mask_for_old.any(0)
                mask_for_old |= (position_indices < im_start_positions_idx[0]) | (position_indices > im_end_positions_idx[-1])
                new_input_ids[new_input_ids == -2] = input_ids[~mask_for_old]
                
                input_ids = new_input_ids.view(batch_size, -1)

        # Modify to allow select bi-directional attention if configured
        bidir_mask = None
        if self.config.bi_directional_attn == "image_tokens":
            image_tokens = self.__cache["image_tokens"].to(input_ids.device)
            c = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
            bidir_mask = (c[:, :, None] & c[:, None, :])
        elif self.config.bi_directional_attn == "within_image":
            # Important! this assumes self._low_res_image_start is used to start images
            is_frame_start = (input_ids == self._frame_start) | (input_ids == self._low_res_image_start)
            frame_id = torch.cumsum(is_frame_start, dim=-1)
            same_frame = frame_id[:, None] <= frame_id[:, :, None]
            image_tokens = self.__cache["image_tokens"].to(input_ids.device)
            c = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
            bidir_mask = (c[:, :, None] & c[:, None, :]) & same_frame
        elif self.config.bi_directional_attn == "image_to_question":
            if images is not None:
                # image tokens can attend to all non-response tokens
                image_tokens = self.__cache["image_tokens"].to(input_ids.device)
                is_image_token = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
                if use_cache:
                    bidir_mask = is_image_token[:, :, None]
                else:
                    bidir_mask = (is_image_token[:, :, None] & (~response_mask[:, None, :]))
        elif self.config.bi_directional_attn is not None:
            raise NotImplementedError(self.config.bi_directional_attn)

        if bidir_mask is not None:
            if subsegment_ids is not None:
                example_id = subsegment_ids // EXAMPLE_SUBSEGMENT_INCREMENT
                bidir_mask = bidir_mask & (example_id[:, None] == example_id[:, :, None])
            attention_mask = attention_mask & (casual_mask | bidir_mask)
        else:
            attention_mask = attention_mask & casual_mask

        if subsegment_ids is not None:
            assert not use_cache, "Subsegment_ids cannot be used with cache."
            subsegment_mask = subsegment_ids.unsqueeze(2) <= subsegment_ids.unsqueeze(1)
            attention_mask = attention_mask & subsegment_mask

        attention_mask = attention_mask.unsqueeze(1)  # for head dimension

        if input_embeddings is not None:
            x = input_embeddings
        elif self.config.shared_low_high_embedding:
            x = self.transformer.wte(torch.where(input_ids == self._image_low_res_id, self._image_high_res_id, input_ids))
        else:
            x = self.transformer.wte(input_ids)

        # Convert mask to a float mask, and possibly combine with `attention_bias`
        if attention_bias is not None:
            attention_bias = torch.where(attention_mask, attention_bias, torch.finfo(x.dtype).min)
        else:
            attention_bias = torch.where(attention_mask, 0, torch.finfo(x.dtype).min)

        if images is not None:
            if low_res_token_pooling is None:
                if isinstance(image_features, list):
                    image_features0 = image_features[0]
                    deepstack_image_features = [[features] for features in image_features[1:]]
                    deepstack_masks = [None]
                    image_features = image_features0
                is_high_res_patch = input_ids.view(-1) == self._image_high_res_id
                if any(is_high_res_patch):
                    x.view(-1, x.shape[-1])[is_high_res_patch] += image_features
                    if deepstack_image_features is not None:
                        image_pos_masks = [is_high_res_patch]
                else:
                    is_image_patch = input_ids.view(-1) == self._image_patch_id
                    x.view(-1, x.shape[-1])[is_image_patch] += image_features
                    if deepstack_image_features is not None:
                        image_pos_masks = [is_image_patch]
            else:
                all_image_features = image_features
                if isinstance(all_image_features[0][0], list):
                    deepstack_image_features = [[None] * 2 for _ in range(len(all_image_features[0][0]) - 1)]
                    deepstack_masks = [None] * 2
                    image_pos_masks = [None] * 2
                for i, input_id in enumerate([self._image_low_res_id, self._image_high_res_id]):
                    image_features, mask = all_image_features[i]
                    if isinstance(image_features, list):
                        for j, features in enumerate(image_features[1:]):
                            deepstack_image_features[j][i] = features
                        image_features = image_features[0]
                    is_image_patch = input_ids.view(-1) == input_id
                    if deepstack_image_features is not None:
                        image_pos_masks[i] = is_image_patch
                        deepstack_masks[i] = mask
                    x = x.clone()
                    x.view(-1, x.shape[-1])[is_image_patch] += image_features.view(
                        -1, image_features.shape[-1]
                    )[mask.view(-1)]

        if enable_cp:
            (
                input_ids,
                labels,
                x,
                loss_masks,
                response_mask,
                position_ids,
                subsegment_ids,
                all_block_kwargs,
                per_block_kwargs,
            ) = self._prepare_cp_inputs(
                input_ids=input_ids,
                labels=labels,
                input_embeds=x,
                loss_masks=loss_masks,
                response_mask=response_mask,
                position_ids=position_ids,
                subsegment_ids=subsegment_ids,
            )
        else:
            per_block_kwargs = {}
            all_block_kwargs = {}

        if images is not None and self.config.debug == "delta_masking1":
            batch_idx = torch.arange(0, batch_size, device=x.device)
            n_patches = token_pooling.shape[-1]
            patch_deltas = images - torch.nn.functional.pad(images[:, :-1], [0, 0, 0, 0, 1, 0])
            high_res_diff = patch_deltas.reshape(batch_size, -1, 588)[
                batch_idx[:, None, None],
                torch.clamp(token_pooling, min=0)
            ].reshape(batch_size, -1, n_patches, 588)
            high_res_diff = high_res_diff * (token_pooling >= 0).unsqueeze(-1)
            high_res_deltas = high_res_diff.square()
            high_res_deltas = high_res_deltas.reshape(batch_size, -1, n_patches*588).sum(-1) / torch.clamp((token_pooling != -1).sum(-1), min=1)
            high_res_deltas = torch.sqrt(high_res_deltas)
            raise ValueError()

        if not self.config.llm.rope:
            # Get positional embeddings.
            # shape: (1, seq_len)
            pos = torch.arange(past_length, past_length + seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
            # shape: (1, seq_len, d_model)
            pos_emb = self.transformer.wpe(pos)  # type: ignore
            x = pos_emb + x

        # Add input + positional embeddings and apply dropout.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.emb_drop(x)  # type: ignore

        # normalized
        if self.config.llm.normalize_input_embeds:
            x = x * (self.config.llm.d_model ** 0.5)

        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        all_hidden_states = []
        for block_idx, block in enumerate(self.transformer.blocks):
            if output_hidden_states:
                # add hidden states
                all_hidden_states.append(x)
            block_kwargs = per_block_kwargs.get(block_idx, {})
            layer_past = None if past_key_values is None else past_key_values[block_idx]
            x, cache = block(
                x,
                attention_bias=attention_bias,
                position_ids=position_ids,
                drop_mask=response_mask,
                layer_past=layer_past,
                use_cache=use_cache,
                **all_block_kwargs,
                **block_kwargs,
            )
            if deepstack_image_features is not None and block_idx in range(len(deepstack_image_features)):
                for i, (is_image_patch, mask) in enumerate(zip(image_pos_masks, deepstack_masks)):
                    image_features = deepstack_image_features[block_idx][i]
                    x = x.clone()
                    if mask is not None:
                        added_features = image_features.view(-1, image_features.shape[-1])[mask.view(-1)]
                    else:
                        added_features = image_features
                    x.view(-1, x.shape[-1])[is_image_patch] += added_features

            if attn_key_values is not None:
                assert cache is not None
                attn_key_values.append(cache)

        if last_logits_only:
            # shape: (batch_size, 1, d_model)
            if append_last_valid_logits is not None:
                last_valid_output = x[
                    torch.arange(x.shape[0], device=x.device), append_last_valid_logits.to(x.device)]
                x = last_valid_output.unsqueeze(1)
            else:
                x = x[:, -1, :].unsqueeze(1)

        # Apply final layer norm.
        # shape: (batch_size, seq_len or 1, d_model)
        x = self.transformer.ln_f(x)  # type: ignore
        if output_hidden_states:
            # add final hidden state post-final-layernorm, following HuggingFace's convention
            all_hidden_states.append(x)

        if response_logits_only:
            assert not append_last_valid_logits
            x = x.view(-1, x.shape[-1])[response_mask.view(-1)]
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))
        else:
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))

            if not last_logits_only and append_last_valid_logits is not None:
                last_valid_logit = logits[
                    torch.arange(logits.shape[0], device=logits.device), append_last_valid_logits]
                logits = torch.cat([logits[:, :-1], last_valid_logit[:, None]], dim=1)
            
        metrics = {}
        internal = {}
        metrics["new_batch_size"] = new_batch_size
        if aux_loss is not None:
            metrics["AuxLoss"] = aux_loss.sum()
        # only for visualization purposes
        if not self.training:
            internal["valid_mask"] = full_valid_mask
            internal["scores"] = scores.reshape(batch_size, -1, scores.shape[-1]) if scores is not None else None
        return OLMoOutput(logits=logits, attn_key_values=attn_key_values, hidden_states=tuple(all_hidden_states) if output_hidden_states else None, metrics=metrics, internal=internal)  # type: ignore[arg-type]
