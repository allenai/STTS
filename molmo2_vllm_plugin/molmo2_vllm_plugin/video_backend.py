from typing import Any, Literal
import numpy as np
import numpy.typing as npt
from io import BytesIO
from vllm.multimodal.video import VideoLoader, VIDEO_LOADER_REGISTRY


@VIDEO_LOADER_REGISTRY.register("molmo2")
class Molmo2VideoBackend(VideoLoader):

    @classmethod
    def get_candidate_target_fps(
        cls,
        video_fps: float,
        sampling_fps: float,
        max_fps: float = 8.0,
    ) -> list[float]:
        """
        Return the subset of `video_fps` factors that remain multiples of `sampling_fps`.

        Examples:
            >>> get_candidate_target_fps(video_fps=6, sampling_fps=2)
            [2, 6]
            >>> get_candidate_target_fps(video_fps=5, sampling_fps=1)
            [1, 5]
            >>> get_candidate_target_fps(video_fps=2, sampling_fps=2)
            [2]
            >>> get_candidate_target_fps(video_fps=5, sampling_fps=2)
            Traceback (most recent call last):
                ...
            ValueError: sampling_fps=2 must divide video_fps=5 to produce consistent frame steps.
        """
        video_fps = int(video_fps)
        sampling_fps = int(sampling_fps)
        max_fps = int(max_fps)

        if sampling_fps is None:
            raise ValueError("sampling_fps must be provided")
        if video_fps <= 0 or sampling_fps <= 0:
            raise ValueError(f"video_fps and sampling_fps must be positive (got {video_fps}, {sampling_fps})")
        if video_fps % sampling_fps != 0:
            raise ValueError(f"sampling_fps={sampling_fps} must divide video_fps={video_fps}.")

        candidates = []
        for candidate in range(sampling_fps, video_fps + 1, sampling_fps):
            if candidate > max_fps:
                break
            if video_fps % candidate == 0:
                candidates.append(float(candidate))
        
        return candidates

    @classmethod
    def sample_times(
        cls,
        duration: float,
        max_frames: int,
        frame_sample_mode: str,
        max_fps: int | None,
        candidate_target_fps: list[float] | None = None,
        **kwargs,
    ) -> npt.NDArray:

        if frame_sample_mode == "fps":
            assert candidate_target_fps is not None
            # Try larger and larger FPSs until we hit one that can't span the video
            sampling_fps = candidate_target_fps[0]
            for candidate_fps in candidate_target_fps[1:]:
                if max_frames / candidate_fps < duration:
                    break
                sampling_fps = candidate_fps
            times = np.arange(0, max_frames) / sampling_fps
            times = times[times < duration]
            return times
        elif frame_sample_mode == "uniform_last_frame":
            if max_fps is not None:
                max_duration = (max_frames-1) / max_fps  # -1 to include the last frame
                if max_duration < duration:
                    times = np.linspace(
                        0, duration, num=max_frames, endpoint=True, dtype=np.float64
                    )
                else:
                    times = np.arange(0.0, stop=duration, step=1/max_fps)
                    times = np.concatenate([times, [duration]], axis=0)
                    assert len(times) <= max_frames
            else:
                times = np.linspace(
                    0, duration, num=max_frames, endpoint=True, dtype=np.float64
                )
            return times
        else:
            raise NotImplementedError(frame_sample_mode)

    @classmethod
    def load_bytes_decord(
        cls,
        data: bytes,
        frame_sample_mode: str | None = None,
        num_frames: int = -1,
        max_fps: int = 2,
        sampling_fps: int = 2,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        import decord

        vr = decord.VideoReader(BytesIO(data), num_threads=1, ctx=decord.cpu(0))
        video_fps = vr.get_avg_fps()

        if frame_sample_mode is None:
            # Use transformers transformers.video_utils.VideoMetadata format
            frames = vr.get_batch(list(range(len(vr)))).asnumpy()
            metadata = {
                "total_num_frames": len(vr),
                "fps": video_fps,
                "duration": len(vr) / video_fps,
                "video_backend": "decord",
                "height": frames.shape[1],
                "width": frames.shape[2],
                # extra field used to control hf processor's video
                # sampling behavior
                "do_sample_frames": True,
            }
            return frames, metadata

        candidate_target_fps: list[float] | None = None
        if frame_sample_mode == "fps":
            candidate_target_fps = cls.get_candidate_target_fps(video_fps, sampling_fps)
        
        time_stamps = vr.get_frame_timestamp(list(range(len(vr))))
        duration = time_stamps[-1][1] - time_stamps[0][0]

        target_timestamps = cls.sample_times(
            duration,
            num_frames,
            frame_sample_mode,
            max_fps,
            candidate_target_fps,
        )
        target_timestamps = np.array(target_timestamps)
        offset = time_stamps[0, 0]

        ix = np.searchsorted(time_stamps[:, 1], target_timestamps + offset, side='right')
        ix = np.minimum(ix, len(time_stamps) - 1)
        frames = vr.get_batch(ix).asnumpy()

        metadata = {
            "total_num_frames": len(vr),
            "fps": video_fps,
            "duration": duration,
            "video_backend": "decord",
            "frames_indices": target_timestamps * video_fps,
            "height": frames.shape[1],
            "width": frames.shape[2],
            # extra field used to control hf processor's video
            # sampling behavior
            "do_sample_frames": False,
        }

        return frames, metadata

    @classmethod
    def load_bytes_pyav(
        cls,
        data: bytes,
        frame_sample_mode: str | None = None,
        num_frames: int = -1,
        max_fps: int = 2,
        sampling_fps: int = 2,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        import av

        # Behaves the same as the old version using `imageio.v3` but avoid extra the dependency
        with av.open(BytesIO(data)) as container:
            video_stream = container.streams.video[0]
            fps = video_stream.average_rate or video_stream.guessed_rate

            it = container.decode(video=0)
            frames = list(it)

            if frame_sample_mode is None:
                # Use transformers transformers.video_utils.VideoMetadata format
                frames = np.stack(
                    [frame.to_ndarray(format="rgb24", channel_last=True) for frame in frames],
                    axis=0,
                )
                metadata = {
                    "total_num_frames": len(frames),
                    "fps": fps,
                    "duration": len(frames) / fps,
                    "video_backend": "pyav",
                    "height": video_stream.height,
                    "width": video_stream.width,
                    # extra field used to control hf processor's video
                    # sampling behavior
                    "do_sample_frames": True,
                }
                return frames, metadata

            stream = container.streams.video[0]
            start = frames[0].pts * stream.time_base
            container_end = stream.duration
            if container_end is not None:
                container_end *= stream.time_base
            if container_end is None or container_end < frames[-1].pts:
                # Some problem with stream duration, so use the frame PTS directly
                # and guess the duration of the last frame
                end = frames[-1].pts * stream.time_base + 1/fps
            else:
                end = container_end
            duration = float(end - start)

            candidate_target_fps: list[float] | None = None
            if frame_sample_mode == "fps":
                candidate_target_fps = cls.get_candidate_target_fps(fps, sampling_fps)

            timestamps = cls.sample_times(
                duration,
                num_frames,
                frame_sample_mode,
                max_fps,
                candidate_target_fps,
            )
            offset = float(start)

            timestamps = np.array(timestamps)
            end_time_stamps = np.array([float(frame.pts * stream.time_base) for frame in frames[1:]] + [duration])
            indices = np.searchsorted(end_time_stamps, timestamps + offset, side='right')
            indices = np.minimum(indices, len(end_time_stamps) - 1)

            frames = [frames[i].to_ndarray(format="rgb24", channel_last=True) for i in indices]

            metadata = {
                "total_num_frames": len(frames),
                "fps": fps,
                "duration": duration,
                "video_backend": "pyav",
                "frames_indices": timestamps * fps,
                "height": frames.shape[1],
                "width": frames.shape[2],
                # extra field used to control hf processor's video
                # sampling behavior
                "do_sample_frames": False,
            }

            return frames, metadata

    @classmethod
    def load_bytes_torchcodec(
        cls,
        data: bytes,
        frame_sample_mode: str | None = None,
        num_frames: int = -1,
        max_fps: int = 2,
        sampling_fps: int = 2,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        import torchcodec

        decoder = torchcodec.decoders.VideoDecoder(data, num_ffmpeg_threads=1)
        video_fps = decoder.metadata.average_fps
        total_frames = decoder.metadata.num_frames

        if frame_sample_mode is None:
            # Convert to THWC format
            frames = decoder.get_frames_at(list(range(total_frames))).data.numpy().transpose(0, 2, 3, 1)
            # Use transformers transformers.video_utils.VideoMetadata format
            metadata = {
                "total_num_frames": total_frames,
                "fps": video_fps,
                "duration": total_frames / video_fps,
                "video_backend": "torchcodec",
                "height": decoder.metadata.height,
                "width": decoder.metadata.width,
                # extra field used to control hf processor's video
                # sampling behavior
                "do_sample_frames": True,
            }
            return frames, metadata
        
        # If the first frame starts at > 0, we effectively clip the video starting at that time
        # since (most) video players would also skip to that time
        time_offset = decoder.metadata.begin_stream_seconds_from_content
        # Note this duration does assume we started playing at `time_offset`
        duration = decoder.metadata.duration_seconds

        candidate_target_fps: list[float] | None = None
        if frame_sample_mode == "fps":
            candidate_target_fps = cls.get_candidate_target_fps(video_fps, sampling_fps)

        target_timestamps = cls.sample_times(
            duration,
            num_frames,
            frame_sample_mode,
            max_fps,
            candidate_target_fps,
        )

        # Floating point/rounding issues might cause `target_timestamps` to be very slightly
        # out-of-bounds, to handle this we sanity check then clip them
        assert all(x >= 0 for x in target_timestamps)
        assert all(x < duration+1e-6 for x in target_timestamps)

        # 1e-6 padding since torchcodec can throw out-of-bounds errors even if you ask for the
        # exact boundary value, we should still get the first/last frame anyway
        max_timestamp = decoder.metadata.end_stream_seconds_from_content - 1e-6
        min_timestamp = decoder.metadata.begin_stream_seconds_from_content + 1e-6
        # Note we avoid using numpy ops here to reduce floating precision issues
        timestamps = [x + time_offset for x in target_timestamps]
        timestamps = [max(min_timestamp, min(max_timestamp, x)) for x in timestamps]
        frames = decoder.get_frames_played_at(timestamps).numpy().transpose(0, 2, 3, 1)
        
        metadata = {
            "total_num_frames": total_frames,
            "fps": video_fps,
            "duration": duration,
            "video_backend": "torchcodec",
            "frames_indices": target_timestamps * video_fps,
            "height": decoder.metadata.height,
            "width": decoder.metadata.width,
            # extra field used to control hf processor's video
            # sampling behavior
            "do_sample_frames": False,
        }

        return frames, metadata

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        backend: Literal["decord", "torchcodec"] = "decord",
        frame_sample_mode: str | None = None,
        num_frames: int = -1,
        max_fps: int = 2,
        sampling_fps: int = 2,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:

        if backend == "torchcodec":
            out = cls.load_bytes_torchcodec(
                data,
                frame_sample_mode,
                num_frames,
                max_fps,
                sampling_fps,
                **kwargs,
            )
        else:
            try:
                out = cls.load_bytes_decord(
                    data,
                    frame_sample_mode,
                    num_frames,
                    max_fps,
                    sampling_fps,
                    **kwargs,
                )
            except Exception as e:
                out = cls.load_bytes_pyav(
                    data,
                    frame_sample_mode,
                    num_frames,
                    max_fps,
                    sampling_fps,
                    **kwargs,
                )
            
        return out