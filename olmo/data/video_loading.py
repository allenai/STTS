import io
import logging
from dataclasses import dataclass
from os.path import dirname, basename
from typing import List, Tuple, Optional

import decord
import numpy as np
from decord import VideoReader, cpu
from imageio import v3 as iio

from olmo.config import BaseConfig
from olmo.io import resource_path

import av
av.logging.set_level(av.logging.PANIC)
decord.logging.set_level(2)


@dataclass
class VideoFrames:
    "Frames from a video and frame metadata"

    frames: np.ndarray
    """Frames as RGB images"""

    time_stamps: np.ndarray
    """Time stamp for each frame"""

    frame_indices: List[int]
    """Index for each frame relative to all frames in the video"""

    target_fps: Optional[float]
    """Target sampling FPS"""

    sampling_augmentation: Optional[str] = None
    """Frame augmentation used"""

    def __post_init__(self):
        assert len(self.time_stamps) == len(self.frames)
        assert len(self.frame_indices) == len(self.frames)
        assert len(self.frames.shape) == 4
        assert self.frames.shape[-1] == 3

    def __len__(self):
        return len(self.frames)

    @property
    def sampled_fsp(self) -> float:
        if self.target_fps is None:
            return (self.time_stamps[1:] - self.time_stamps[:-1]).mean()
        else:
            return self.target_fps


def get_sampling_fps(
    video_fps: float,
    max_frames: int,
    total_frames: int,
    frame_sample_mode: str,
    candidate_sampling_fps: Tuple[float],
) -> float:
    """
    Get the sampling fps that best spans the video and has the most frames sampled
    """
    if frame_sample_mode == "uniform":
        return None

    num_frames_sampled = 0
    selected_sampling_fps = None
    for sampling_fps in candidate_sampling_fps:
        step_size = max(int(video_fps / sampling_fps), 1)
        num_frames_sampled_at_fps = int(total_frames / step_size)
        if num_frames_sampled == 0:
            if "uniform" in frame_sample_mode:
                if num_frames_sampled_at_fps > max_frames:
                    break
            selected_sampling_fps = sampling_fps
            num_frames_sampled = num_frames_sampled_at_fps

        else:
            # the candidate sampling fps increases so frame count can't decrease
            assert num_frames_sampled <= num_frames_sampled_at_fps
            if num_frames_sampled_at_fps > max_frames:
                # choose the sampling fps that spans the video
                continue

            elif num_frames_sampled_at_fps > num_frames_sampled:
                # both are less than max_frames, choose the one with higher density of frames sampled
                selected_sampling_fps = sampling_fps
                num_frames_sampled = num_frames_sampled_at_fps
    return selected_sampling_fps


def get_frame_times_and_chosen_fps(selected_sampling_fps, total_frames, max_frames, video_fps):
    if selected_sampling_fps is None:
        frame_indices = np.linspace(0, total_frames, max_frames, endpoint=False, dtype=int)
    else:
        step_size = max(int(video_fps / selected_sampling_fps), 1)
        frame_indices = np.arange(0, total_frames, step_size)
    if len(frame_indices) > max_frames:
        frame_indices = frame_indices[:max_frames]
    return selected_sampling_fps, frame_indices


@dataclass
class VideoSampler:
    is_training: bool
    max_frames: int = 8
    frame_sample_mode: str = "fps",
    candidate_sampling_fps: Tuple[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)

    def __call__(self, video_fps, total_frames):
        if self.frame_sample_mode == "uniform_randomized":
            aug = None
            if total_frames <= self.max_frames:
                indices = np.arange(0, total_frames, dtype=np.int32)
                step = 1
            else:
                step = total_frames // self.max_frames
                indices = np.arange(0, self.max_frames, dtype=np.int32) * step
                if np.random.random() > 0.3 and self.is_training:
                    remainder = total_frames - step * self.max_frames
                    lb, ub = -step*2//3, remainder
                    offset = np.random.randint(-step//2, remainder)
                    indices[1:] += offset
                    assert indices[1] > 0 and indices[-1] < total_frames
                    aug = "RE"
            return step / video_fps, indices, aug
        else:
            selected_sampling_fps = get_sampling_fps(video_fps, self.max_frames, total_frames, self.frame_sample_mode, self.candidate_sampling_fps)
            sampling_fps, frame_indices = get_frame_times_and_chosen_fps(selected_sampling_fps, total_frames, self.max_frames, video_fps)
            return selected_sampling_fps, frame_indices, None


def get_duration(container, video_stream):
    if video_stream.duration is not None:
        return float(video_stream.duration * video_stream.time_base)

    end_time = None
    if "DURATION" in video_stream.metadata:
        # Some videos store the duration in the metadata
        try:
            hours, minutes, seconds = [float(x) for x in video_stream.metadata["DURATION"].split(":")]
            return seconds + minutes*60 + hours*60*60
        except ValueError as e:
            pass

    container.seek(2**40, backward=True)  # seek to the last key-frame
    for frame in container.decode(video=0):  # go to the last frame
        last_frame = frame
    # Have to basically guess as to how long this frame should be presented,
    # In many of these cases the correct presentation time is presumably whatever is
    # needed to match the audio stream (which might have an actual duration), but
    # we don't want use the audio timing so we just use the FPS instead
    return last_frame.time + 1/float(video_stream.guessed_rate)


def load_video_av(video_path, frame_sampler, clip=None):
    with av.open(video_path) as container:
        video_stream = container.streams.video[0]
        fps = video_stream.guessed_rate
        total_frames = video_stream.frames
        if total_frames == 0:  # number of frames is unknown, resort to counting manually
            for _ in container.decode(video=0):
                total_frames += 1
            container.seek(0)

        if clip is not None:
            duration = get_duration(container, video_stream)
            if clip[0] > duration:
                raise ValueError(f"Invalid clip, start={clip[0]} but video duration={duration}")
            if clip[1] > (duration+2):
                raise ValueError(f"Invalid clip, end={clip[1]} but video duration={duration}")
            start_index = round((clip[0] / duration) * total_frames)
            end_index = min(round((clip[1] / duration) * total_frames), total_frames)
            sampled_fsps, indices, aug = frame_sampler(fps, start_index-end_index)
            indices = np.array(indices) + start_index
        else:
            start_time = 0
            sampled_fsps, indices, aug = frame_sampler(fps, total_frames)
        indices = np.array(indices)
        indices.sort()
        on_index = 0
        frames = []
        exact_time_steps = []
        for ix, frame in enumerate(container.decode(video=0)):
            if ix == indices[on_index]:
                frames.append(frame.to_ndarray(format='rgb24', channel_last=True))
                exact_time_steps.append(frame.time)
                on_index += 1
                if on_index == len(indices):
                    break
        assert on_index == len(indices)
        exact_time_steps = np.array(exact_time_steps)
        return VideoFrames(np.stack(frames), exact_time_steps, indices, sampled_fsps, aug)


def load_decord_video(
    video_path: str,
    sampler: VideoSampler,
    clip_start_time: float= None,
    clip_end_time: float = None,
) -> VideoFrames:
    """
    Load a video and returns frames as RGB numpy array.
    """
    vr = VideoReader(video_path, num_threads=1, ctx=cpu(0))

    # Get video properties
    video_fps = vr.get_avg_fps()  # Get FPS

    if clip_start_time is not None:
        time_stamps = vr.get_frame_timestamp(list(range(len(vr))))
        assert clip_start_time <= clip_end_time
        if time_stamps[-1, 1] < clip_start_time:
            raise ValueError(f"Clip start time after video end path={video_path}, video_end={time_stamps[-1, 1]:0.2f}, clip_start={clip_start_time}")
        if (time_stamps[-1, 1]*1.03 + 1) < clip_end_time:
            raise ValueError(f"Clip end time after video end path={video_path}, video_end={time_stamps[-1, 1]:0.2f}, clip_end={clip_end_time}")
        # Find the first frame larger than clip_start_time
        start_frame = np.searchsorted(time_stamps[:, 0], clip_start_time, side="right")
        start_frame -= 1  # start with the previous frame
        if start_frame >= len(vr) - 1:
            start_frame = len(vr) - 2
            end_frame = len(vr) - 1
        else:
            end_frame = start_frame + 1 + np.searchsorted(time_stamps[start_frame+1:, 1], clip_end_time, side="left")
        start_offset = start_frame
        total_frames = end_frame - start_frame + 1
    else:
        total_frames = len(vr)  # Total frame count
        start_offset = 0

    # select fps that fits as many frame in context
    sampling_fps, frame_indices, aug = sampler(video_fps, total_frames)
    frame_times = np.array([i / int(video_fps) for i in frame_indices])

    # shift frame indices to start to index for clip start index
    frame_indices += start_offset
    frames = vr.get_batch(frame_indices).asnumpy()
    return VideoFrames(
        frames,
        frame_times,
        frame_indices,
        sampling_fps,
        aug
    )


def load_pyav_video(
    video_path: str,
    sampler: VideoSampler,
    clip_start_time: float= None,
    clip_end_time: float = None,
) -> VideoFrames:
    """
    Load a video and returns frames as RGB numpy array.
    """
    meta = iio.immeta(video_path)
    video_fps = meta["fps"]
    all_frames = list(iio.imiter(video_path, plugin="pyav"))
    total_frames = len(all_frames)

    start_offset = 0

    if clip_start_time:
        start_offset = int(clip_start_time * video_fps)

        assert clip_end_time is not None
        meta = iio.immeta(video_path)
        if 'duration' in meta:
            clip_end_time = min(clip_end_time, meta['duration'])
        total_frames = min(total_frames, int(clip_end_time * video_fps)) - start_offset

    sampling_fps, frame_indices, aug = sampler(video_fps, total_frames)

    # shift frame indices to start to index for clip start index
    frame_indices += start_offset

    frame_indices = set(frame_indices)
    if all_frames is not None:
        frames = [all_frames[i] for i in sorted(frame_indices)]
    else:
        frame_idx, frames = 0, []
        all_frames = []
        for frame in iio.imiter(video_path, plugin="pyav"):
            if frame_idx in frame_indices:
                frames.append(frame)
            frame_idx += 1
            if len(frames) == len(frame_indices):
                break

    frame_times = np.array([i / int(video_fps) for i in frame_indices])
    return VideoFrames(
        np.stack(frames),
        frame_times,
        frame_indices,
        sampling_fps,
        aug
    )


def load_video_decord_or_pyav(
    video_path: str,
    sampler: VideoSampler,
    clip
):
    """
    Load a video and returns frames as RGB numpy array.
    """
    if clip is None:
        clip = (None, None)
    try:
        outputs = load_decord_video(video_path, sampler, clip[0], clip[1])
    except:
        # Don't rely on this. Ideally, post process all the clips / videos to be h264 compatible and use decord all the time.
        outputs = load_pyav_video(video_path, sampler, clip[0], clip[1])
    return outputs


def load_video_frames(video_path, frame_sampler: VideoSampler, clip=None) -> VideoFrames:
    video_path = resource_path(dirname(video_path), basename(video_path)).as_posix()
    return load_video_decord_or_pyav(video_path, frame_sampler, clip)