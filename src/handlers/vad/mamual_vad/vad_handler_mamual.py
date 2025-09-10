import enum
import math
import os
from abc import ABC
from typing import cast, Dict, Optional, Tuple

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from chat_engine.common.handler_base import HandlerBase, HandlerDetail, HandlerDataInfo, HandlerBaseInfo
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from engine_utils.general_slicer import SliceContext, slice_data


class ManualVADConfigModel(HandlerBaseConfigModel, BaseModel):
    # Manual VAD doesn't need speaking_threshold, but keep other timing configs
    # speaking_threshold: float = Field(default=0.5)  # Not needed for manual VAD
    start_delay: int = Field(default=2048)
    end_delay: int = Field(default=5000)
    buffer_look_back: int = Field(default=1024)
    speech_padding: int = Field(default=512)


class SpeakingStatus(enum.Enum):
    PRE_START = enum.auto()
    START = enum.auto()
    END = enum.auto()


class HumanAudioVADContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config: ManualVADConfigModel = ManualVADConfigModel()
        self.speaking_status = SpeakingStatus.END

        self.clip_size = 512

        self.audio_history = []
        self.history_length_limit = 0

        self.speech_length: int = 0
        self.silence_length: int = 0

        self.shared_states = None
        # Manual VAD specific: track record_on state changes
        self.previous_record_on: bool = False

        self.model_state: Optional[np.ndarray] = None
        self.slice_context: Optional[SliceContext] = None

        self.speech_id: int = 0

    def reset(self):
        self.audio_history.clear()
        self.speech_length = 0
        self.silence_length = 0
        self.slice_context.flush()

    def _update_status_on_pre_start(self, clip: np.ndarray, _timestamp: Optional[int] = None):
        if self.speech_length >= self.config.start_delay:
            head_sample_id = None
            self.speaking_status = SpeakingStatus.START
            sample_num_to_fetch = self.config.buffer_look_back + self.config.start_delay
            slice_num_to_fetch = math.ceil(sample_num_to_fetch / self.clip_size)
            audio_clips = []
            for history_entry in self.audio_history[-slice_num_to_fetch:]:
                history_clip, history_timestamp = history_entry
                if head_sample_id is None:
                    head_sample_id = history_timestamp
                audio_clips.append(history_clip)
            output_audio = np.concatenate(audio_clips, axis=0)
            output_audio = np.concatenate(
                [np.zeros(self.config.speech_padding, dtype=clip.dtype), output_audio], axis=0)
            self.speech_id += 1
            logger.info("Start of human speech")
            extra_args =  {
                "human_speech_start": True,
                "pre_padding": self.config.speech_padding,
            }
            if head_sample_id is not None:
                extra_args["head_sample_id"] = head_sample_id
                logger.info(f"VAD pre_start to start got timestamp {head_sample_id}")
            return output_audio, extra_args
        else:
            if self.silence_length > 0:
                logger.info("Back to not started status")
                self.speaking_status = SpeakingStatus.END
            return None, {}

    def _update_status_on_start(self, clip: np.ndarray, timestamp: Optional[int] = None):
        if self.silence_length >= self.config.end_delay:
            self.speaking_status = SpeakingStatus.END
            output_audio = np.concatenate(
                [clip, np.zeros(self.config.speech_padding, dtype=clip.dtype)], axis=0)
            logger.info("End of human speech")
            extra_args =  {
                "human_speech_end": True,
                "post_padding": self.config.speech_padding,
            }
            if timestamp is not None:
                extra_args["head_sample_id"] = timestamp
                logger.info(f"VAD start to start got timestamp {timestamp}")
            return output_audio,  extra_args
        else:
            return clip, {"head_sample_id": timestamp}

    def _update_status_on_end(self, _clip: np.ndarray, _timestamp: Optional[int] = None):
        if self.speech_length > 0:
            logger.info("Pre start of new human speech")
            self.speaking_status = SpeakingStatus.PRE_START
        return None, {}

    def _append_to_history(self, clip: np.ndarray, timestamp: Optional[int] = None):
        self.audio_history.append((clip, timestamp))
        while 0 < self.history_length_limit < len(self.audio_history):
            self.audio_history.pop(0)

    def update_status(self, current_record_on: bool, clip: np.ndarray,
                      timestamp: Optional[int]=None) -> Tuple[Optional[np.ndarray], Dict]:
        """Manual VAD: Update status based on record_on state changes instead of speech probability"""
        self._append_to_history(clip, timestamp)
        
        # Debug log for state tracking
        # logger.debug(f"Manual VAD: current_record_on={current_record_on}, previous_record_on={self.previous_record_on}, speaking_status={self.speaking_status}")
        
        # Detect record_on state changes
        record_on_changed = current_record_on != self.previous_record_on
        
        if record_on_changed:
            logger.info(f"Manual VAD: record_on state changed from {self.previous_record_on} to {current_record_on}")
            
            if current_record_on and not self.previous_record_on:
                # Start recording: false -> true
                logger.info("Manual VAD: Starting recording (record_on: false -> true)")
                self.speaking_status = SpeakingStatus.START
                self.previous_record_on = current_record_on
                
                # Prepare audio with padding for speech start
                output_audio = np.concatenate(
                    [np.zeros(self.config.speech_padding, dtype=clip.dtype), clip], axis=0)
                
                extra_args = {
                    "human_speech_start": True,
                    "pre_padding": self.config.speech_padding,
                }
                if timestamp is not None:
                    extra_args["head_sample_id"] = timestamp
                    logger.debug(f"Manual VAD: Speech start with timestamp {timestamp}")
                
                return output_audio, extra_args
                
            elif not current_record_on and self.previous_record_on:
                # Stop recording: true -> false
                logger.info("Manual VAD: Stopping recording (record_on: true -> false)")
                self.speaking_status = SpeakingStatus.END
                self.previous_record_on = current_record_on
                
                # Prepare audio with padding for speech end
                output_audio = np.concatenate(
                    [clip, np.zeros(self.config.speech_padding, dtype=clip.dtype)], axis=0)
                
                extra_args = {
                    "human_speech_end": True,
                    "post_padding": self.config.speech_padding,
                }
                if timestamp is not None:
                    extra_args["head_sample_id"] = timestamp
                    logger.debug(f"Manual VAD: Speech end with timestamp {timestamp}")
                
                logger.info(f"[DEBUG] Manual VAD: Setting human_speech_end=True in extra_args: {extra_args}")
                return output_audio, extra_args
        
        # No state change, continue with current behavior
        if self.speaking_status == SpeakingStatus.START and current_record_on:
            # Continue recording
            # logger.debug("Manual VAD: Continue recording")
            return clip, {"head_sample_id": timestamp}
        
        # Not recording or no state change
        # logger.debug("Manual VAD: Not recording or no state change")
        return None, {}


class ManualVADHandler(HandlerBase, ABC):
    def __init__(self):
        super().__init__()
        self.model = None

    def get_handler_info(self):
        return HandlerBaseInfo(
            config_model=ManualVADConfigModel
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config = None):
        # Manual VAD doesn't need to load any model
        logger.info("Manual VAD: No model loading required for manual VAD")
        self.model = None  # Explicitly set to None

    def create_context(self, session_context: SessionContext, handler_config = None) -> HandlerContext:
        context = HumanAudioVADContext(session_context.session_info.session_id)
        context.shared_states = session_context.shared_states
        if isinstance(handler_config, ManualVADConfigModel):
            context.config = handler_config
        
        # Manual VAD: Initialize record_on state from shared_states
        context.previous_record_on = session_context.shared_states.record_on
        logger.info(f"Manual VAD: Context created with initial record_on={context.previous_record_on}")
        
        # No model state needed for manual VAD
        context.model_state = None
        
        context.slice_context = SliceContext.create_numpy_slice_context(
            slice_size=context.clip_size,
            slice_axis=0,
        )
        context.history_length_limit = math.ceil((context.config.start_delay + context.config.buffer_look_back)
                                                 / context.clip_size)
        return context

    def start_context(self, session_context, handler_context):
        pass

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("human_audio", 1, 16000))

        inputs = {
            ChatDataType.MIC_AUDIO: HandlerDataInfo(
                type=ChatDataType.MIC_AUDIO
            )
        }
        outputs = {ChatDataType.HUMAN_AUDIO: HandlerDataInfo(
                type=ChatDataType.HUMAN_AUDIO,
                definition=definition
            )
        }
        return HandlerDetail(
            inputs=inputs,
            outputs=outputs,
        )

    # Manual VAD doesn't need inference method - removed

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        context = cast(HumanAudioVADContext, context)
        output_definition = output_definitions.get(ChatDataType.HUMAN_AUDIO).definition
        if not context.shared_states.enable_vad:
            return
        if inputs.type != ChatDataType.MIC_AUDIO:
            return

        audio = inputs.data.get_main_data()
        if audio is None:
            return
        audio_entry = inputs.data.get_main_definition_entry()
        sample_rate = audio_entry.sample_rate
        audio = audio.squeeze()

        timestamp = None
        if inputs.is_timestamp_valid():
            timestamp = inputs.timestamp

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32767

        context.slice_context.update_start_id(timestamp[0], force_update=False)

        for clip in slice_data(context.slice_context, audio):
            head_sample_id = context.slice_context.get_last_slice_start_index()
            
            # Manual VAD: Use record_on state instead of speech probability
            current_record_on = context.shared_states.record_on
            
            audio_clip, extra_args = context.update_status(current_record_on, clip, timestamp=head_sample_id)
            
            human_speech_end = extra_args.get("human_speech_end", False)
            human_speech_start = extra_args.get("human_speech_start", False)
            timestamp = extra_args.get("head_sample_id", head_sample_id)
            speech_id = f"speech-{context.session_id}-{context.speech_id}"
            
            # Debug logging for speech events
            if human_speech_start:
                logger.info(f"Manual VAD: Human speech started, speech_id={speech_id}")
                context.speech_id += 1
            elif human_speech_end:
                logger.info(f"Manual VAD: Human speech ended, speech_id={speech_id}")
                # Note: We don't disable enable_vad for manual VAD as it should remain active
                # context.shared_states.enable_vad = False  # Commented out for manual VAD
                context.reset()
            
            if audio_clip is not None:
                output = DataBundle(output_definition)
                output.set_main_data(np.expand_dims(audio_clip, axis=0))
                for flag_name, flag_value in extra_args.items():
                    output.add_meta(flag_name, flag_value)
                    if flag_name == "human_speech_end" and flag_value:
                        logger.info(f"[DEBUG] Manual VAD: Added human_speech_end=True to output meta, speech_id={speech_id}")
                output.add_meta("speech_id", speech_id)
                output_chat_data = ChatData(
                    type=ChatDataType.HUMAN_AUDIO,
                    data=output
                )
                if timestamp >= 0:
                    output_chat_data.timestamp = timestamp, sample_rate
                yield output_chat_data

    def destroy_context(self, context: HandlerContext):
        pass
